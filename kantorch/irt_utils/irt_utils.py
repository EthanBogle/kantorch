"""This file contains three classes to assist with IRT tasks:
* LabelIndexMap: A data structure that creates and stores a map between hashable "labels" and indices, such that
    the indices used run from 0 to [number of labels] - 1.
* IndexParameterMap: A module that maps indices (provided as a torch.tensor of some integer dtype) to a set of stored
    parameters via indexing.
* BinaryIRTSimulator: Uses a user-provided probability response function to generate, save, load, and maintain IRT datasets
    (i.e. datasets in which each data point consists of some item parameters, some respondent parameters, and
    a binary label).
"""

import os
import pickle as pkl

import torch
import torch.nn as nn

class LabelIndexMap:  # Does not subclass nn.Module
    """A data structure that creates and stores a map between hashable "labels" and indices, such that
    the indices used run from 0 to [number of labels] - 1.

    Functionally, it is a pure python class, and it should not be used within the training loop of an
    ML program.

    A typical use case involves:
    1. feeding in the list of labels to generate the initial map,
    2. converting all of the labels in the dataset to indices,
    3. (optionally) saving the resulting indices as well as this class instance,
    4. performing training to associate indexes with parameter values (e.g. using IndexParameterMap below),
    5. associating each label with its corresponding learned parameter values using this class as an intermediary.

    Because all operations for this class are run natively in python, it is recommended to perform them as
    infrequently as possible, especially for large datasets. In particular, either convert all labels to
    indices before entering the training loop, or for even larger datasets, save the results of the label conversion
    as part of data preprocessing and save this map instance using the .save() and .load() methods.
    """

    def __init__(self):
        """Initializes the class"""
        self.size = 0
        self.li_map = {}  # label-to-index map
        self.il_map = {}  # index-to-label map

    def __len__(self):
        return self.size

    def empty(self):
        """Returns True if the structure is empty"""
        return self.size == 0

    def add_labels(self, labels, expect_empty=False):
        """
        Indexes the given labels as described above, adding them to the map. It is acceptable for there
        to be duplicates (including with existing labels), and deduplication will be performed before indexing.

        Args:
            labels (list of hashable items): labels which must be indexed
            expect_empty (bool): if True, raises an error if the LabelIndexMap is not empty to start

        Returns:
            new, total: number of new label entries added, total number of labels now in map
        """
        if expect_empty and not self.empty():
            raise RuntimeError("Attempted to add labels to a non-empty LabelIndexMap with expect_empty=True")

        labels_seen = set(self.li_map.keys())
        new_labels = []
        for label in labels:
            if label not in labels_seen:
                new_labels.append(label)
                labels_seen.add(label)
        
        for label in new_labels:
            self.li_map[label] = self.size
            self.il_map[self.size] = label
            self.size += 1

        return len(new_labels), self.size

    def labels_to_indices(self, labels):
        """Returns the list of indices which correspond to the provided labels. KeyError results if
        an unknown label is seen.

        Note: The result is returned as a list of python ints. It is up to the user to coerce this
        list to the fastest/most helpful data type for their application.
        """
        return [self.li_map[label] for label in labels]

    def indices_to_labels(self, indices):
        """Given an iterable of indices, returns a list of the corresponding labels. KeyError results if
        an unknown index is seen."""
        return [self.il_map[index] for index in indices]

    def save(self, filename):
        """Saves a .pkl file containing all elements of this class"""
        with open(filename, 'w') as fp:
            pkl.dump((self.size, self.li_map, self.il_map), fp)

    def load(self, filename):
        """Loads a provided .pkl file containing all elements of this class"""
        with open(filename, 'r') as fp:
            self.size, self.li_map, self.il_map = pkl.load(fp)


class IndexParameterMap(nn.Module):
    """
    A class that maps indices (provided as a torch.tensor of some integer dtype) to a set of stored
    parameters via indexing.
    """

    def __init__(self, *args, **kwargs):
        """
        No special initialization (initialization needs to be done using init_from_tensor()).
        """
        super().__init__(*args, **kwargs)
        self.parameter_tensor = None

    def init_from_tensor(self, tensor, n=None):
        """Initialize using the provided raw tensor. Either the tensor must be 2-dimensional (representing
        initial parameters for all indices explicitly), or it must be 1-dimensional and n must be specified
        (representing using the same initial parameters for all indices)."""

        if tensor.ndim == 2 and n is None:
            self.parameter_tensor = nn.Parameter(tensor)
        elif tensor.ndim == 1 and n is not None:
            self.parameter_tensor = nn.Parameter(tensor.repeat(n, 1))
        else:
            raise ValueError("Incorrect combination of inputs to init_from_tensor()")

    def forward(self, index_tensor):
        """
        Returns a torch array of size list(index_tensor.shape) + [parameters dimension]
        
        Args:
            index_tensor: A torch.tensor of integer indices.
        """
        return self.parameter_tensor[index_tensor]


class BinaryIRTSimulator:
    """Uses a user-provided probability response function to generate, save, load, and maintain IRT datasets
    (i.e. datasets in which each data point consists of some item parameters, some respondent parameters, and
    a binary label).
    
    Attributes:
        self.response_fn: Response function for computing probabilities

        dataset_folder: The folder where this class instance will read and/or write datasets
        dataset_prefix: The prefix used on the filename for a dataset. Will be 'dataset_' unless
            changed with set_dataset_folder().
        dataset_id_num_digits: The number of digits used when formatting the integer identifier
            for a dataset. Will be 2 unless changed with set_dataset_folder().
        dataset_extension: The file extension to use. Will be '.pt' unless changed with
            set_dataset_folder().
            
            For example: if dataset_folder='myfolder/', dataset_prefix='dataset_', dataset_id_num_digits=2, and
            dataset_extension='.pt', then the saved datasets will be 'myfolder/dataset_00.pt',
            'myfolder/dataset_01.pt', 'myfolder/dataset_02.pt', etc.

        stored_item_params
        stored_resp_params
        stored_probs
        stored_outcomes
    """

    def __init__(self):
        # For computing dataset
        self.response_fn = None

        # For saving and loading
        self.dataset_folder = None
        self.dataset_prefix='dataset_'
        self.dataset_id_num_digits=2
        self.dataset_extension = '.pt'

        # Stored dataset: These are all updated simultaneously
        self.stored_item_params = None
        self.stored_resp_params = None
        self.stored_probs = None
        self.stored_outcomes = None

    def set_dataset_folder(self, dataset_folder, dataset_prefix=None, dataset_id_num_digits=None, dataset_extension=None):
        """Updates self.dataset_folder, self.dataset_prefix, and self.dataset_id_num_digits.
        
        A value of None leaves the previous value unchanged."""
        if dataset_folder is not None:
            self.dataset_folder = dataset_folder
        if dataset_prefix is not None:
            self.dataset_prefix = dataset_prefix
        if dataset_id_num_digits is not None:
            self.dataset_id_num_digits = dataset_id_num_digits
        if dataset_extension is not None:
            self.dataset_extension = dataset_extension

    def has_stored_dataset(self):
        """Checks if there is a stored, well-formed dataset."""
        i = self.stored_item_params
        r = self.stored_resp_params
        p = self.stored_probs
        o = self.stored_outcomes

        if any([t is None for t in [i, r, p, o]]):
            return False
        if not all([isinstance(t, torch.tensor) for t in [i, r, p, o]]):
            return False
        if not i.ndim == 2 or not r.ndim == 2 or not p.ndim == 1 or not o.ndim == 1:
            return False
        if not (len(i) == len(o) and len(r) == len(o) and len(p) == len(o)):
            return False
        if not torch.all((p >= 0.0) | (p <= 1.0)).item():
            return False
        if not torch.all((o == 0.0) | (o == 1.0)).item():
            return False
        return True        

    def save_dataset(self, n=None, exists_ok=None):
        """Saves the currently stored dataset to a new file.
        
        Args:
            n (int): What dataset id to use when saving. If None, save to the first available
                unused dataset id. (So for example, if dataset_00.pt, dataset_01.pt, and dataset_03.pt already
                exist, n=None would save to dataset_02.pt)
            exists_ok (bool or None): If n is specified, then True will overwrite a preexisting file, and False
                will error if a file already exists with this n with the same prefix and in the same folder.
                (Errors if not None while n is None.)
        """
        # Validate that internal dataset is ready to save
        if not self.has_stored_dataset():
            raise RuntimeError('No stored dataset or dataset is not well-formed')
        
        # Depending on inputs, determine full_filename to save dataset at
        if n is not None:
            filename = self.dataset_prefix + f'{n:0{self.dataset_id_num_digits}}' + self.dataset_extension
            full_filename = os.path.join(self.dataset_folder, filename)
            if exists_ok is False and os.path.exists(full_filename):
                raise FileExistsError(f'File {filename} already exists in the desired folder')
            # full_filename is set
        else: # n is None
            if exists_ok is not None:
                raise ValueError('exists_ok specified even though it is irrelevant if n is None')
            taken_filenames = os.listdir(self.dataset_folder)
            candidate_n = 0
            while True:
                candidate_filename = self.dataset_prefix + f'{candidate_n:0{self.dataset_id_num_digits}}' + self.dataset_extension
                if candidate_filename in taken_filenames:
                    candidate_n += 1
                else:
                    full_filename = os.path.join(self.dataset_folder, candidate_filename)
                    break

        # Actually do the saving here:
        print(f'Saving stored dataset to {full_filename}')
        torch.save((self.stored_item_params, self.stored_resp_params, self.stored_probs, self.stored_outcomes), full_filename)

    def load_dataset(self, n):
        """Loads the dataset with dataset id n, according to the stored dataset_folder, dataset_prefix, and
        dataset_id_num_digits attributes."""
        filename = self.dataset_prefix + f'{n:0{self.dataset_id_num_digits}}' + self.dataset_extension
        full_filename = os.path.join(self.dataset_folder, filename)
        self.stored_item_params, self.stored_resp_params, self.stored_probs, self.stored_outcomes = torch.load(full_filename)
        print(f'Loaded stored dataset from {full_filename}')

    def return_stored_dataset(self):
        """Returns the currently-stored dataset as a tuple (item_params, resp_params, probs, outcomes).
        The first two are 2d tensors, the last is a 1d tensor of 0-1 values. All three have the
        same length. If no dataset is currently stored by this class instance, all three values
        are None.
        
        The currently-stored dataset is updated either when a new dataset is sampled or when a
        dataset is loaded from file.
        """
        return self.stored_item_params, self.stored_resp_params, self.stored_probs, self.stored_outcomes

    def set_response_fn(self, response_fn):
        """Set the response function to be response_fn.
        
        It is the user's responsibility to ensure that response_fn has the correct signature.
        In particular, the function will be called as
            probs = response_fn(item_params, resp_params)
        where item_params is a 2d torch.tensor of item parameters, resp_params is a 2d torch.tensor
        of respondent parameters, both item_params and resp_params have the same length, and
        probs should be a 1d torch.tensor of probabilty values between 0 and 1, of the same length
        as the two input tensors. The first dimension of the two inputs, in other words, should be
        treated as a batch dimension.

        For example, suppose that the item parameter dimension was 1, and the
        respondent parameter dimension was 2, and for the sake of illustration, suppose that the response
        function we wanted to use was

                        { 0 if sum of parameters < 0
        probability =   { sum of parameters if sum of parameters between 0 and 1
                        { 1 if sum of parameters > 1

        This is one possible response function that encodes this:
                        
        def response_fn(item_params, resp_params):
            # Input item_params is a torch.tensor of shape (n, 1)
            # Input resp_params is a torch.tensor of shape (n, 2)
            assert item_params.ndim == 2 and resp_params.ndim == 2
            total = torch.sum(item_params, dim=1) + torch.sum(resp_params, dim=1)
            return torch.clamp(total, 0, 1)
        """
        self.response_fn = response_fn

    def sample(self, item_params, resp_params, n=1, tile=False):
        """Generate and store a dataset using the given item parameters and respondent parameters.
        
        Args:
            item_params (2d torch.tensor): The item parameters to use. Each row is a distinct set of
                item parameters
            resp_params (2d torch.tensor): The respondent parameters to use. Each row is a distinct set
                of respondent parameters
            n: The number of times to sample each item-respondent pair. Default 1.
            tile (bool): If False (default), treat the given item and respondent parameters as paired.
                In this case the two tensors must have the same length. If True, generate all possible
                pairs between the given respondent and item parameters.                
        """
        
        # If we are tiling, readjust the item_params and resp_params
        if tile:
            item_params = torch.repeat_interleave(item_params, repeats=len(resp_params), dim=0)
            resp_params = resp_params.repeat(len(item_params), 1)
        elif len(item_params) != len(resp_params):
            # If not tiling, check that item_params and resp_params have the same length
            raise ValueError('item_params and resp_params must have same length unless tile=True')

        # Account for n (don't do anything if n==1 for efficiency)
        if n != 1:
            item_params = torch.repeat_interleave(item_params, repeats=n, dim=0)
            resp_params = torch.repeat_interleave(resp_params, repeats=n, dim=0)

        # Get simulated binary outcomes
        probs = self.response_fn(item_params, resp_params)
        outcomes = torch.bernoulli(probs)

        self.stored_item_params = item_params
        self.stored_resp_params = resp_params
        self.stored_probs = probs
        self.stored_outcomes = outcomes

    def resample_same_probabilities(self):
        """Keeps the same stored item parameters, respondent parameters, and probabilities, and only resamples
        the binary results."""
        self.stored_outcomes = torch.bernoulli(self.stored_probs)