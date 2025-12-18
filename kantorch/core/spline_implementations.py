"""Implementations of functions for evaluating spline bases.

Currently includes: BSpline, ISpline
"""

import torch

from .config import debug_mode as DEBUG_MODE

BSPLINE_VALID_METHODS = ['Cox-de Boor']

def BSpline(x, grid, k, method):
    """Computes the output of the inputs x on the b-spline basis functions defined by grid and k
    
    Args:
        x: A torch.Tensor, each of whose inputs we want to evaluate on each b-spline function
        grid: The grid of knots to use
        k: The degree (not the order) of b-spline function to use
        method (str): Which method to use. Current options: 'Cox-de Boor'

    Returns:
        A torch.Tensor of shape (list(x.shape) + [len(grid) - k - 1])
    """
    # Validation checks
    if len(grid) - k - 1 <= 0:
        raise ValueError(f'grid (length {len(grid)}) is not long enough to define any splines of degree {k}')
    if method not in BSPLINE_VALID_METHODS:
        raise ValueError(f'method given ({method}) is not in {BSPLINE_VALID_METHODS}')
    
    # These checks are not generally done
    if DEBUG_MODE:
        if not isinstance(x, torch.Tensor):
            raise TypeError('x is not torch.Tensor')
        if not isinstance(grid, torch.Tensor):
            raise TypeError('grid is not torch.Tensor')
        if not grid.ndim == 1:
            raise ValueError(f'grid should be 1-dimensional (is {grid.ndim}-dimensional)')
        if not torch.all(grid[:-1] <= grid[1:]):
            raise ValueError(f'grid is not nondecreasing')
    
    # Implement Cox-de Boor recursion
    # Inspired by the pykan implementation (in B_batch), but done iteratively
    if method == 'Cox-de Boor':
        #################################
        # Cox-de Boor recursion
        #
        # Given a set of knots t_0, t_1, ... t_n, let B_{i,p}(t) be the
        # B-spline basis function of degree p that has support [t_i, t_{i+p+1}].
        # Note that the support range is dependent on the degree p. Also note that,
        # functionally, the support of a degree-p spline is p+1 knot intervals (e.g. a degree-0 B-spline
        # has a support of 1 knot interval, whereas a degree-3 spline has a support of 4 knot intervals).
        # Consequently, the number of B-spline functions that can be constructed along n knots is n-1-p.
        # 
        # The Cox-de Boor recursion states that for all indices 0<=i<=n-1, degree p=0, and inputs t:
        #       B_{i,0}(t) = 1 if (t_i <= t < t_{i+1}) else 0
        # and for all indices 0<=i<=n-1-p, degrees p>1, and inputs t:
        #       B_{i,p}(t) = ((t-t_i)/(t_{i+p}-t_i))*B_{i,p-1}(t) + ((t_{i+p+1}-t)/(t_{i+p+1}-t_{i+1}))*B_{i+1,p-1}(t)
        #
        # Given an input tensor x, let us represent some indexed element of x by x[jkl]. Then we store the
        # values B_{i,p}(x[jkl]) in a tensor current_values, such that
        #       current_values[jkl,i] = B_{i,p}(x[jkl])
        # 
        # Given an input tensor x, we construct a tensor of shape [x.shape, len(grid) - k - 1)
        #
        #################################
        p = 0
        # Do p=0 base case
        # Expand the 1d grid tensor of length n to an (x.ndim+1) dimensional tensor of shape (1, 1, ..., 1, n)
        # This ensures correct broadcasting in the next step
        n = len(grid)
        # grid = grid.reshape(x.ndim*[1] + [n])
        current_values = (x.unsqueeze(-1) >= grid[:-1]) * (x.unsqueeze(-1) < grid[1:])
        current_values = current_values.to(x.dtype)
        # current_values.shape == x.shape + (n-1,)
        if DEBUG_MODE:
            assert current_values.shape == x.shape + (n-1,)
        while p < k:
            p += 1  # We do the recursion equation for p=1 up to k

            # Implicitly, we are computing the equation for indices 0 <= j < n-p
            new_values = ((x.unsqueeze(-1) - grid[:n-p-1]) / (grid[p:n-1] - grid[:n-p-1])) * current_values[...,:-1] \
                         + ((grid[p+1:] - x.unsqueeze(-1)) / (grid[p+1:] - grid[1:n-p])) * current_values[...,1:]
            # new_values.shape == x.shape + (n-1-p,)
            if DEBUG_MODE:
                assert new_values.shape == x.shape + (n-1-p,)
        
            current_values = new_values

        return current_values

    # elif method == 'some_other_method':
    #     implementation_of_method
    #     return output
    
    raise RuntimeError('Should not have reached this point in the code')


def ISpline(x, grid, k, b_spline_method):
    """Computes the output of the inputs x on the i-spline basis functions defined by grid and k
    
    Args:
        x: A torch.Tensor, each of whose inputs we want to evaluate on each i-spline function
        grid: The grid of knots to use
        k: The degree 1 of the i-spline functions to use. That is, if k=4, then i-splines will be
            of degree 4.
        method (str): Which method to use for evaluating b-splines (as a component of evaluating i-splines).
            For valid options, see BSpline documentation

    Returns:
        A torch.Tensor of shape (list(x.shape) + [len(grid) - (k-1) - 1])
    """

    # Validation checks
    if len(grid) - (k-1) - 1 <= 0:
        raise ValueError(f'grid (length {len(grid)}) is not long enough to define any splines of degree {k}')
    if b_spline_method not in BSPLINE_VALID_METHODS:
        raise ValueError(f'method given ({b_spline_method}) is not in {BSPLINE_VALID_METHODS}')
    
    # These checks are not generally done
    if DEBUG_MODE:
        if not isinstance(x, torch.Tensor):
            raise TypeError('x is not torch.Tensor')
        if not isinstance(grid, torch.Tensor):
            raise TypeError('grid is not torch.Tensor')
        if not grid.ndim == 1:
            raise ValueError(f'grid should be 1-dimensional (is {grid.ndim}-dimensional)')
        if not torch.all(grid[:-1] <= grid[1:]):
            raise ValueError(f'grid is not nondecreasing')
    
    #################################
    # Computation of I-Splines
    #
    # Given a set of knots t_0, t_1, ... t_n, let I_{i,k}(t) be the I-spline basis function of degree k that is
    # 0 on (-infty, t_i], between 0 and 1 on (t_i, t_{i+k}), and 1 on [t_{i+k}, infty), where we only consider
    # 0 <= i <= n-k.
    # 
    # 
    # We do the following:
    #   1. We extend the grid t_0, t_1, ... t_n with values t_{n+1}, ... t_{n+k}. The exact manner of grid extension
    #       doesn't actually matter.
    #   2. We then compute B_{i,k}(t) for all 0 <= i <= n-1.
    #   3. If t < t_0, immediately return 0, and if t >= t_n, immediately return 1
    #   4. Determine j such that t_j <= t < t_{j+1}
    #   5. I_{i,k}(t) is then the sum of B_{m,k}(t) for i <= m <= j.

    # Step 1: Extend grid
    extension_interval_length = grid[-1] - grid[-2]
    grid_extension_start = grid[-1] + extension_interval_length
    grid_extension = torch.linspace(grid_extension_start, grid_extension_start + (k - 1) * extension_interval_length, k).to(grid.device)
    assert len(grid_extension) == k
    extended_grid = torch.cat([grid, grid_extension])

    # Step 2: Compute B-splines
    b_spline_values = BSpline(x, extended_grid, k, method=b_spline_method)
    # Shape is x.shape + (n,)

    # Step 3:
    above_lower_bound_mask = x >= grid[0]
    below_upper_bound_mask = x < grid[-1]

    # Step 4
    j_tensor = (torch.searchsorted(grid, x, side='right') - 1).to(x.device)
    # Values of -1 correspond to less than grid[0]. Values of len(grid) correspond to at least grid[-1].
    # To avoid running into errors, clamp (we'll overwrite the out-of-bounds values later):
    j_tensor = torch.clamp(j_tensor, 0, len(grid)-2)

    # Step 5:
    cumulative_sum = torch.cumsum(b_spline_values, dim=-1)
    # This appears to be the only reasonable way to do this based on chats with Gemini:
    indexing_tuple = tuple([torch.arange(d) for d in j_tensor.shape] + [j_tensor])
    sum_to_j_inclusive_b_spline_values = cumulative_sum[indexing_tuple]
    sum_i_inclusive_to_j_inclusive = sum_to_j_inclusive_b_spline_values.unsqueeze(-1) - torch.nn.functional.pad(cumulative_sum[...,:-1], pad=(1,0), value=0)

    j_ge_i_mask = j_tensor.unsqueeze(-1) >= torch.arange(0, len(grid)-1, 1, dtype=torch.int, device=x.device)

    sum_i_inclusive_to_j_inclusive = sum_i_inclusive_to_j_inclusive[...,:len(grid)-k]
    
    sum_i_inclusive_to_j_inclusive *= above_lower_bound_mask.unsqueeze(-1) * below_upper_bound_mask.unsqueeze(-1) * j_ge_i_mask[...,:len(grid)-k]
    
    sum_i_inclusive_to_j_inclusive += ~below_upper_bound_mask.unsqueeze(-1)

    return sum_i_inclusive_to_j_inclusive