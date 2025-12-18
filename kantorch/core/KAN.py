"""Defines the KAN class."""

import torch.nn as nn
import matplotlib.pyplot as plt

from .activations import Activation, NullActivation

class KAN(nn.Module):
    """A class that models a Kolmogorov-Arnold Network of arbitrary depth and layer widths, providing convenient ways to
    access and modify individual activation functions as well as properly chaining them together.

    This class is designed primarily as a container for the activation functions, which must be Activation objects.
    It automates the forward pass, and performs message passing and status collection automatically for any
    Activations which utilize those capabilities.

    Class methods allow directly working with activations via indexing, but activations can also be identified via tags.
    A particular activation can have multiple tags, and operations can be applied to all activation function positions
    that have a specified tag.

    This class stores the activation functions self.activations as a list of lists of lists of Activations. We use the convention that
    indices l, i, j identify the activation function whose inputs come from the lth layer (where the KAN input is layer 0),
    which takes the ith input from that layer to the jth output of the next layer. For example, in a [2,5,1] KAN, in layer
    l=0, i runs from 0 to 1, and j runs from 0 to 4, for a total of 2*5=10 activation functions. In layer l=1, i runs from
    0 to 4, and j can only be 0, for a total of 5*1=5 activation functions. l=0,1 accounts for all layers.
    
    self.tags is stored via the same structure, with the l,i,j entry being a python set of tags for the corresponding
    activation function position.
    """

    def __init__(self, shape):
        """Initializes the network with a specified shape. All activations start out as NullActivation,
        and must be replaced before forward() is called to avoid an error. There are no tags initially.

        Args:
            shape: A specification of the shape of the network. The format is a list [x, y, z, ...],
            where the first entry is the input dimension, the last entry is the output dimension,
            and each entry in-between is the corresponding hidden layer dimension. For reference,
            the Komogorov-Arnold Theorem states that any continuous multivariable function of n
            inputs can be expressed as an [n, 2n+1, 1] KAN. Depending on the complexity of the function
            we are trying to learn, however, more layers, wider layers, or narrower layers may be 
            more effective in actually learning the function in question than this theoretical
            worst-case minimum.
        """
        super().__init__()

        self.shape = shape

        self.activations = nn.ModuleList([
            nn.ModuleList([
                nn.ModuleList(
                    [NullActivation() for j in range(shape[l+1])]
                )
                for i in range(shape[l])]
            ) for l in range(len(shape)-1)]
        )

        self.tags = [[[set() for j in range(shape[l+1])] for i in range(shape[l])] for l in range(len(shape)-1)]

    def shapes_consistent(self):
        """Debugging function that checks if self.shape is consistent with the structures of self.activations and self.tags
        
        Returns: boolean"""

        if len(self.activations) != len(self.shape)-1 or len(self.tags) != len(self.shape)-1:
            return False

        for l in range(len(self.shape)-1):
            in_size_expected = self.shape[l]
            out_size_expected = self.shape[l+1]
            act_array = self.activations[l]
            tag_array = self.tags[l]
            if len(act_array) != in_size_expected or len(tag_array) != in_size_expected:
                return False
            for sublist_act, sublist_tag in zip(act_array, tag_array):
                if len(sublist_act) != out_size_expected or len(sublist_tag) != out_size_expected:
                    return False

        return True
    
    def null_act_positions(self):
        """Debugging function that returns a list of all activation function positions that haven't been initialized
        (i.e. have an Activation of type NullActivation)"""
        null_act_index_tuples = []
        for l in range(len(self.shape) - 1):
            for i in range(self.shape[l]):
                for j in range(self.shape[l+1]):
                    if isinstance(self.activations[l][i][j], NullActivation):
                        null_act_index_tuples.append((l,i,j))
        return null_act_index_tuples
                    

    def forward(self, x, messages=None):
        """Args:
            x: A tensor whose final dimension has size self.shape[0]. All other dimensions are treated as batch dimensions.
            messages: Initial messages, if any, to pass as inputs to the first layer Activations. If not None, format must
                be a list of lists, where the outer list has length self.shape[0].

        Evaluates the batch of inputs through the complete KAN network. This function also handles message passing and
        status return from Activations that support it.

        Returns:
            output: The output tensor from the KAN, whose shape is the same as x except that the final dimension
                now has size self.shape[-1]
            messages: The list of message outputs generated from the final Activations, if any, structured as a list
                of lists
            statuses: The list of status outputs generated from each Activation execution, structured as a list

        Note: The order of the outer list in "messages" will be consistent with the order of dimensions in "output".
        However, the order of the inner lists in "messages" and the order of the list "statuses" should not be relied upon.
        """

        if x.shape[-1] != self.shape[0]:
            raise ValueError(f'Expected input x to have final dimension of size {self.shape[0]}, but got {x.shape[-1]} instead')
        
        statuses = []
        
        preact_x = [x[..., i] for i in range(self.shape[0])]
        if messages is None:
            preact_messages = [[] for _ in range(self.shape[0])]  # No initial messages
        else:
            preact_messages = messages

        for l in range(len(self.shape) - 1):
            individual_postacts = [[None for j in range(self.shape[l+1])] for i in range(self.shape[l])]
            postact_messages = [[] for j in range(self.shape[l+1])]
            for i in range(self.shape[l]):
                for j in range(self.shape[l+1]):
                    output, message, status = self.activations[l][i][j](preact_x[i], preact_messages[i])
                    individual_postacts[i][j] = output
                    if message is not None:
                        postact_messages[j].append(message)
                    if status is not None:
                        statuses.append(status)

            postact_x = [sum([individual_postacts[i][j] for i in range(self.shape[l])]) for j in range(self.shape[l+1])]
            preact_x = postact_x
            preact_messages = postact_messages
        
        output = preact_x
        messages = preact_messages

        return output, messages, statuses

    def add_tag(self, index_tuple, tag):
        """Adds tag at index_tuple (l,i,j) if not already present"""
        l, i, j = index_tuple
        self.tags[l][i][j].add(tag)

    def remove_tag(self, index_tuple, tag, missing_ok=True):
        """Removes tag at index_tuple (l,i,j) if present. Throws an error if tag is absent and missing_ok=False"""
        l, i, j = index_tuple
        if missing_ok:
            self.tags[l][i][j].discard(tag)
        else:
            try:
                self.tags[l][i][j].remove(tag)
            except KeyError as e:
                raise KeyError(f'Method call .remove_tag({index_tuple}, {tag}, missing_ok={missing_ok}) tried to remove missing tag.') from e

    def clear_tags(self, index_tuple=None):
        """Clears all tags if index_tuple=None, else clears all tags at index_tuple (l,i,j)"""
        if index_tuple is not None:
            l, i, j = index_tuple
            self.tags[l][i][j] = {}
        else:
            for l in range(len(self.shape) - 1):
                for i in range(self.shape[l]):
                    for j in range(self.shape[l+1]):
                        self.tags[l][i][j] = {}
    
    def tag_layer(self, l, tag):
        """Tags activations from layer l with tag. Useful for working with uniform behavior within layers."""
        for i in range(self.shape[l]):
            for j in range(self.shape[l+1]):
                self.add_tag((l,i,j), tag)
    
    def tag_layer_by_input(self, l, i, tag):
        """Tags activations from layer l which take input from node i with tag. Useful for distinguishing
        how the activations of the first layer will be initialized."""
        for j in range(self.shape[l+1]):
            self.add_tag((l,i,j), tag)

    def tag_layer_by_output(self, l, j, tag):
        """Tags activations from layer l which give output to node j with tag."""
        for i in range(self.shape[l]):
            self.add_tag((l,i,j), tag)

    def tag_all(self, tag):
        """Tags all activations with tag."""
        for l in range(len(self.shape) - 1):
            for i in range(self.shape[l]):
                for j in range(self.shape[l+1]):
                    self.add_tag((l,i,j), tag)

    def make_activation(self, init_func, index_tuple=None, tag=None, missing_ok=False):
        """Uses the provided function to create an activation function, which is assigned to
        the network activation(s) indicated by the other arguments.

        Args:
            init_func: The output of running init_func() must be an Activation (else an error
                will be raised), and will be set as the new activation function
            index_tuple: If present, an (l,i,j) tuple specifying which position to replace
            tag: If present, will replace the activations at all positions with this tag
            missing_ok: If a tag is provided and missing_ok is False, raise an error if no
                positions have the specified tag. (This argument is ignored if index_tuple is provided.)
        
        Note 1: Exactly one of index_tuple and tag must be provided.
        
        Note 2: If tag is provided and multiple locations in the KAN have this tag, this method
        runs init_func() once per separate location.
        """
        if index_tuple is None and tag is None:
            raise ValueError('either index_tuple or tag must be specified')
        if index_tuple is not None and tag is not None:
            raise ValueError('only one of index_tuple and tag should be specified')

        if index_tuple is not None:
            l, i, j = index_tuple
            new_act = init_func()
            if not isinstance(new_act, Activation):
                raise ValueError('Call to init_func() returned result that was not an Activation')
            self.activations[l][i][j] = new_act

        if tag is not None:
            tag_found = False
            for l in range(len(self.shape) - 1):
                for i in range(self.shape[l]):
                    for j in range(self.shape[l+1]):
                        if tag in self.tags[l][i][j]:
                            tag_found = True
                            new_act = init_func()
                            if not isinstance(new_act, Activation):
                                raise ValueError('Call to init_func() returned result that was not an Activation')
                            self.activations[l][i][j] = new_act
            if not missing_ok and not tag_found:
                raise RuntimeError(f'Method call to .make_activation with tag {tag} and missing_ok={missing_ok}) found no positions with this tag.')

    def set_activation(self, act, index_tuple=None, tag=None, catch_multiassignment=True, missing_ok=False):
        """Assigns the provided Activation object to the position indicated by the other arguments

        Args:
            act: the Activation object to be assigned (otherwise produces an error)
            index_tuple: If present, an (l,i,j) tuple specifying which position to replace
            tag: If present, will replace the activation at the position with this tag
            catch_multiassignment: If True (default), raises an error if tag is specified but
                multiple positions in the network exist with that tag.
            missing_ok: If False (default), raises an error if tag is specified but no positions
                in the network exist with that tag.

        Note 1: If the same activation instance is assigned to multiple activations,
            those two activations will be "tied" to be identical, and the result will
            behave differently than if independent copies of the object were used.
            Since this is almost never the intended behavior, the user must either
            use two separate calls to set_activation(), or explicitly set
            catch_multiassignment=False.
        
        Note 2: Exactly one of index_tuple and tag must be provided.
        """
        if index_tuple is None and tag is None:
            raise ValueError('either index_tuple or tag must be specified')
        if index_tuple is not None and tag is not None:
            raise ValueError('only one of index_tuple and tag should be specified')
        
        if not isinstance(act, Activation):
            raise ValueError('act must be an Activation object')

        if index_tuple is not None:
            l, i, j = index_tuple
            self.activations[l][i][j] = act

        if tag is not None:
            num_replaced = 0
            for l in range(len(self.shape) - 1):
                for i in range(self.shape[l]):
                    for j in range(self.shape[l+1]):
                        if tag in self.tags[l][i][j]:
                            self.activations[l][i][j] = act
                            num_replaced += 1
            if catch_multiassignment and num_replaced >= 2:
                raise RuntimeError(f'Attempted to assign a single Activation instance to {num_replaced} positions in a single call to .set_activation(). If this is intended behavior, please use catch_multiassignment=False')
            if not missing_ok and num_replaced == 0:
                raise RuntimeError(f'Attempted to assign an Activation instance to tag {tag}, but no positions with tag found. If this is intended behavior, please use missing_ok=True')

    def enforce_constraints(self):
        """Calls the .enforce_constraints() method of all stored Activations. Should be called immediately after optimizer.step().
        See documentation for Activation.enforce_contraints() for more info.
        
        TODO: Future functionality may be added to use indexing or tagging to more precisely control which Activations
        we call .enforce_constraints() on."""
        for l in range(len(self.shape) - 1):
                for i in range(self.shape[l]):
                    for j in range(self.shape[l+1]):
                        self.activations[l][i][j].enforce_constraints()

    def make_plots(self, n=1000):
        """Plots the stored activation functions
        
        Args:
            n: Number of (evenly-spaced) x-values to use for plotting each activation function

        Returns: list of matplotlib.figure.Figure objects (the l-th figure is the figure for the l-th layer)
        """

        figures = []

        for l in range(len(self.shape) - 1):
            n_inputs = self.shape[l]
            n_outputs = self.shape[l+1]
            fig, axs = plt.subplots(nrows=n_inputs, ncols=n_outputs, squeeze=False, figsize=[6.4*n_outputs, 4.8*n_inputs])

            for i in range(n_inputs):
                for j in range(n_outputs):
                    ax = axs[i][j]
                    act = self.activations[l][i][j]
                    tags = self.tags[l][i][j]

                    # Try to get plotting points. If that fails, just don't plot any points
                    try:
                        x, y = act.get_plot_points(n=n)
                        ax.plot(x, y)
                    except NotImplementedError:
                        pass

                    ax.set_title(f'input {i}, output {j} (type {type(act).__name__}, tags {tags})')
            
            fig.suptitle(f'Layer {l} activations')
            plt.close(fig)
            figures.append(fig)

        return figures