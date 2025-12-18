"""Defines the FunctionList template class and some built-in FunctionList subclasses"""


import torch
import torch.nn as nn

from .spline_implementations import BSpline, ISpline

# Modified from PyTorch's _forward_unimplemented
def _num_functions_unimplemented(self, *input) -> None:
    """Get the number of functions that this FunctionList implicitly evaluates.
    
    Should be overridden by all subclasses.
    """
    raise NotImplementedError(
        f'FunctionList subclass [{type(self).__name__}] is missing the required "num_functions" method'
    )


class FunctionList(nn.Module):
    """Template class that represents a list of univariate functions.

    A fully-implemented subclass should do the following:
    1. It must call super().__init__() at the beginning of its __init__().
    2. It must have forward() defined as follows: If [f_1, f_2, ..., f_n] is the list of functions
    implicitly represented by this class, and if x is a 1d torch.Tensor, then forward(x) should be
    a 2d torch.Tensor with shape (len(x), n) whose ij-th entry is f_i(x[j]). This applies even if n=1.
    More generally, if the input x has more than 1 dimension, all of its dimensions are treated as batch
    dimensions, with the output having shape (list(x.shape) + [n]).
    3. It must implement num_functions(), which must return n (otherwise shape problems will ensue).
     
    Subject to these constraints, the template-user is free to use any implementation they desire.
    The constraints are intentionally minimal in order to allow the user to write the most efficient
    possible implementation.
    """

    def __init__(self):
        """Initializes Module superclass. All subclasses of FunctionList must call
        super().__init__() at the beginning of their own __init__().
        """
        super().__init__()

    # This is supposed to be another function definition of sorts, so it is outside of __init__()
    num_functions = _num_functions_unimplemented

class ConstFunction(FunctionList):
    """A FunctionList which always returns a single fixed constant value. Default value with no arguments is 1."""

    def __init__(self, const_value=1):
        super().__init__()
        self.value = const_value

    def num_functions(self):
        return 1
    
    def forward(self, x):
        return torch.unsqueeze(torch.full_like(x, self.value), dim=-1)

class SingleFunction(FunctionList):
    """A FunctionList which represents a single fixed function determined by the user.
    Instances of this class may, for example, be used to represent baseline functions with global
    support (or the contextual equivalent of global support), in order to speed up training.

    The provided function must act elementwise on tensors. Note that the output has 1 more dimension than
    the input, to be consistent with other FunctionList subclasses that represent more than 1 function.
    """

    def __init__(self, function):
        """Args:
            function: The function to be applied to inputs. Note that the function is applied directly to input tensors
            and so must already be constructed to act elementwise on tensors
        """
        super().__init__()
        self.function = function

    def num_functions(self):
        return 1

    def forward(self, x):
        """Args:
            x: A 1d tensor

        Returns:
            output: The function self.function applied elementwise to x, then converted to have shape (n, 1)
        """
        return torch.unsqueeze(self.function(x), dim=-1)



class UniformBSplineBasis(FunctionList):
    """Represents a B-spline basis along a uniform set of knots.
    
    For attributes, see the inputs to __init__(). Note that self.min, self.max are the only continuous
    attributes, and therefore the only ones which can themselves be a function of learnable parameters.
    """
    
    def __init__(self, k, min, max, range_spec='full_expressiveness', num_intervals=None, basis_size=None, method='Cox-de Boor'):
        """Initialize the class.
        
        Args:
            k: the degree of the b-splines used; the support of each b-spline is therefore k+1 grid intervals
            min, max: The range over which the function is intended to be defined.
                Note: The set_range() method can be used to set the min and max at any time, thus allowing
                the min and max to be parameterized by learnable parameters.
            range_spec: Indicates more precisely what the min and max are supposed to represent. Options are:
                'full_expressiveness' (default): The basis should have full expression over this range. This will
                    cause the basis functions to "leak" outside the range in order to accomodate full expression.
                'support': All basis functions should have support within this range and be 0 outside of it. Basis
                    functions will not "leak" outside the range, however grid intervals near the edge of the range
                    will not have as much freedom of expression.            
            num_intervals: The number of intervals to divide the range of maximum expressivity into
            basis_size: The number of basis functions to use
                Note: Users must specify num_intervals or basis_size, but not both
            method: method to use for computing values. See BSpline function documentation for
                allowed methods
        
        Note: the uniform grid is implicitly computed from self.min, self.max and self.num_intervals (which itself is computed
        at __init__() time) each time that the forward function is run. This allows for the self.min and self.max values to be
        parameterized and learnable, if so desired.
        """
    
        super().__init__()
    
        if k < 0:
            raise ValueError(f'k must be greater than or equal to 0')
        self.k = k

        self.set_range(min, max)

        if range_spec not in ['full_expressiveness', 'support']:
            raise ValueError(f"range_spec should be one of ['full_expressiveness', 'support']")
        self.range_spec = range_spec
        
        # Set self.num_intervals (and validate input values along the way)
        if num_intervals is None and basis_size is None:
            raise ValueError('At least one of num_intervals and basis_size must be specified')
        elif num_intervals is not None and basis_size is not None:
            raise ValueError('Only one of num_intervals and basis_size should be specified')
        elif num_intervals is not None:  # and basis_size is None
            if num_intervals <= 0:
                raise ValueError('num_intervals must be at least 1')
            self.num_intervals = num_intervals
        else:  # num_intervals is None and basis_size is not None
            if basis_size <= 0:
                raise ValueError('basis_size must be at least 1')
            if range_spec == 'full_expressiveness':  # and basis_size is not None
                self.num_intervals = basis_size - k
                if self.num_intervals <= 0:
                    raise ValueError('basis_size must be at least k for full expressivity on at least one grid interval')
            elif range_spec == 'support':  # and basis_size is not None
                self.num_intervals = basis_size + k

        # Incompatible methods are caught at forward
        self.method = method

    def num_functions(self):
        # Same logic as for deriving self.num_intervals from basis_size in __init__(), but in reverse
        if self.range_spec == 'full_expressiveness':
            return self.num_intervals + self.k
        elif self.range_spec == 'support':
            return self.num_intervals - self.k
        else:
            raise RuntimeError(f'self.range_spec somehow acquired invalid value {self.range_spec}')

    def make_grid(self):
        # Suppose that we divide the range min to max into num_intervals segments of length (max-min)/num_intervals.
        # To get full expressivity on this range, we need num_intervals+k basis functions, for a total of num_intervals+2k+1
        # segment boundaries, running from min - k*segment_length to max + k*segment_length.
        #
        # Otherwise the grid only needs to run from min to max, for a total of num_intervals+1 segment boundaries.

        interval_length = (self.max - self.min)/self.num_intervals

        if self.range_spec == 'full_expressiveness':
            start = self.min - self.k*interval_length
            end = self.max + self.k*interval_length
            steps = self.num_intervals + 2*self.k + 1
            return torch.linspace(start, end, steps)
        elif self.range_spec == 'support':
            start = self.min
            end = self.max
            steps = self.num_intervals + 1
            return torch.linspace(start, end, steps)
        else:
            raise RuntimeError(f'self.range_spec somehow acquired invalid value {self.range_spec}')

    def set_range(self, min, max):
        if not min < max:
            raise ValueError('min is not less than max')
        self.min = min
        self.max = max

    def forward(self, x):
        grid = self.make_grid().to(x.device)
        return BSpline(x, grid, self.k, self.method)
        


class UniformISplineBasis(FunctionList):
    """Represents an I-spline basis along a uniform set of knots.
    
    For attributes, see the inputs to __init__(). Note that self.min, self.max are the only continuous
    attributes, and therefore the only ones which can themselves be a function of learnable parameters.
    """
    
    def __init__(self, k, min, max, range_spec='full_expressiveness', num_intervals=None, basis_size=None, b_spline_method='Cox-de Boor'):
        """Initialize the class.
        
        Args:
            k: the degree of the i-splines used; the range of non-0/1 values of each i-spline is therefore k grid intervals
                (e.g. k=4 will use i-splines of degree 4)
            min, max: The range over which the function is intended to be defined.
                Note: The set_range() method can be used to set the min and max at any time, thus allowing
                the min and max to be parameterized by learnable parameters.
            range_spec: Indicates more precisely what the min and max are supposed to represent. Options are:
                'full_expressiveness' (default): The basis should have full expression over this range. This will
                    cause the basis functions to "leak" outside the range in order to accomodate full expression.
                'noninteger': All basis functions should have values between 0 and 1 within this range, be 0 below it, and be 1
                    above it. Non-endpoint behavior will not "leak" outside the range, however grid intervals near the edge of
                    the range will not have as much freedom of expression.
            num_intervals: The number of intervals to divide the provided range into
            basis_size: The number of basis functions to use
                Note: Users must specify num_intervals or basis_size, but not both
            b_spline_method: method to use for computing b-spline values (as an intermediate step to computing i-spline values).
                See BSpline function documentation for allowed methods
                
        Note: the uniform grid is implicitly computed from self.min, self.max and self.num_intervals (which itself is computed
        at __init__() time) each time that the forward function is run. This allows for the self.min and self.max values to be
        parameterized and learnable, if so desired.
        """
    
        super().__init__()
    
        if k < 1:
            raise ValueError(f'k must be greater than or equal to 1')
        self.k = k

        self.set_range(min, max)

        if range_spec not in ['full_expressiveness', 'noninteger']:
            raise ValueError(f"range_spec should be one of ['full_expressiveness', 'noninteger']")
        self.range_spec = range_spec
        
        # Set self.num_intervals (and validate input values along the way)
        if num_intervals is None and basis_size is None:
            raise ValueError('At least one of num_intervals and basis_size must be specified')
        elif num_intervals is not None and basis_size is not None:
            raise ValueError('Only one of num_intervals and basis_size should be specified')
        elif num_intervals is not None:  # and basis_size is None
            if num_intervals <= 0:
                raise ValueError('num_intervals must be at least 1')
            self.num_intervals = num_intervals
        else:  # num_intervals is None and basis_size is not None
            if basis_size <= 0:
                raise ValueError('basis_size must be at least 1')
            if range_spec == 'full_expressiveness':  # and basis_size is not None
                self.num_intervals = basis_size - (k-1)
                if self.num_intervals <= 0:
                    raise ValueError('basis_size must be at least k-1 for full expressivity on at least one grid interval')
            elif range_spec == 'noninteger':  # and basis_size is not None
                self.num_intervals = basis_size + (k-1)

        # Incompatible methods are caught at forward
        self.b_spline_method = b_spline_method

    def num_functions(self):
        # Same logic as for deriving self.num_intervals from basis_size in __init__(), but in reverse
        if self.range_spec == 'full_expressiveness':
            return self.num_intervals + (self.k-1)
        elif self.range_spec == 'noninteger':
            return self.num_intervals - (self.k-1)
        else:
            raise RuntimeError(f'self.range_spec somehow acquired invalid value {self.range_spec}')

    def make_grid(self):
        # Suppose that we divide the range min to max into num_intervals segments of length (max-min)/num_intervals.
        # To get full expressivity on this range, we need num_intervals+(k-1) basis functions, for a total of num_intervals+2(k-1)+1
        # segment boundaries, running from min - (k-1)*segment_length to max + (k-1)*segment_length.
        #
        # Otherwise the grid only needs to run from min to max, for a total of num_intervals+1 segment boundaries.

        interval_length = (self.max - self.min)/self.num_intervals

        if self.range_spec == 'full_expressiveness':
            start = self.min - (self.k-1)*interval_length
            end = self.max + (self.k-1)*interval_length
            steps = self.num_intervals + 2*(self.k-1) + 1
            return torch.linspace(start, end, steps)
        elif self.range_spec == 'noninteger':
            start = self.min
            end = self.max
            steps = self.num_intervals + 1
            return torch.linspace(start, end, steps)
        else:
            raise RuntimeError(f'self.range_spec somehow acquired invalid value {self.range_spec}')

    def set_range(self, min, max):
        if not min < max:
            raise ValueError('min is not less than max')
        self.min = min
        self.max = max

    def forward(self, x):
        grid = self.make_grid().to(x.device)
        return ISpline(x, grid, self.k, self.b_spline_method)