"""Defines the Activation template class and some built-in Activation subclasses"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class Activation(nn.Module):
    """A template class representing an activation function. Each activation function in a KAN object
    must be an Activation object.
    
    A valid user-defined Activation object must call super().__init__() at the beginning of its __init__().

    A valid user-defined Activation object must define the forward() function. The forward() function is called
    automatically by a containing KAN as forward(x, messages), where:
        * x is a tensor of values to which the activation function implicitly represented by this class must be
            applied elementwise, and
        * messages is a list of message returns from all of the previous activation functions (which may influence
            the function applied or may be used exclusively for computing regularization terms)
    When called by a containing KAN, forward is expected to return three outputs:
        output: The result of applying the implicitly represented function elementwise to x
        message: A message output, which will be included among the list of messages passed to the message argument of
            the next Activation to which output is also passed
        status: A status output, which will be included among the list of status outputs returned by the KAN's forward call
    
    Subject to these constraints, the template-user is free to use any implementation they desire.
    The constraints are intentionally minimal in order to allow the user to write the most useful
    possible implementation.
    
    There are several other methods that can be defined, but are optional.

    If there are constraints that the user must check/enforce after every gradient step, the user can redefine
    enforce_constraints(). By default, enforce_constraints() is a no-op. This method is typically called
    whenever the method of the same name is called by a containing KAN, but can also be called directly from the
    Activation instance if it is not used in a containing KAN.

    If the user wishes to plot the function, the user can define the method get_plot_bounds(), so that it returns
    a tuple (x_lower_bound, x_upper_bound). If implemented, the get_plot_points() and simple_plot() methods will work.
    """

    def __init__(self):
        """Initializes Module superclass. All subclasses of Activation must call
        super().__init__() at the beginning of their own __init__().
        """
        super().__init__()

    def enforce_constraints(self):
        """Redefine this method if you need to check/enforce constraints after every gradient step. This method
        is automatically called by a containing KAN's own .enforce_constraints() method, which should be called
        by the KAN's user immediately after all gradient steps. Unless redefined, is a no-op."""
        pass

    def get_plot_bounds(self):
        """Redefine this method if you want to plot the stored activation function by using the get_plot_points()
        or simple_plot() methods. Unless redefined, just returns None, which signals to these two methods that
        get_plot_bounds() is not yet implemented. If redefined, the return value must be a tuple (lower_bound, upper_bound).
        """
        return None

    def get_plot_points(self, n=1000):
        """
        Evaluates this Activation's activation function at a uniform span of x-values, and returns both the
        x-values and the y-values. The x-value bounds are found by calling get_plot_bounds(), which must be
        implemented by the user before get_plot_points() will work.

        Args:
            n: The number of evenly-spaced x-values to use (default 1000)
        
        Returns:
            x: 1d tensor of x-values of size n
            y: 1d tensor of y-values of size n
        """
        bounds = self.get_plot_bounds()
        if bounds is None:
            raise NotImplementedError('Called get_plot_points() or simple_plot() without first defining get_plot_bounds()')
        lb, ub = bounds

        x = torch.linspace(lb, ub, n)
        with torch.no_grad():
            y = self(x, [])[0]  # Empty messages (for now); ignore message and status results
        return x, y

    def simple_plot(self, n=1000, title=None):
        """Generates and returns a basic plot of this Activation's activation function. For more involved plots,
        it is recommended to call get_plot_points() and build the desired plot manually from there.
        
        Args:
            n: Number of evenly-spaced x-values to use (default 1000)
            title: Plot title (only if not None)

        Returns:
            fig, ax: matplotlib.pyplot figure (of 1 axis) and axis
        """

        x, y = self.get_plot_points(n=n)

        # plotting
        fig, ax = plt.subplots()
        ax.plot(x, y)
        if title is not None:
            ax.set_title(title)
        
        return fig, ax

class NullActivation(Activation):
    """Represents an "undefined" activation function. Used in all newly-created KANs as a placeholder,
    and must be replaced before the KAN's forward pass can be run."""

    def __init__(self):
        super().__init__()

    def forward(self, x, messages):
        raise NotImplementedError(
            f'Attempted to call .forward() on a NullActivation, which is supposed to serve as a placeholder. '
            + 'If this error originated from a KAN.forward() call, please ensure that all placeholder '
            + 'NullActivations have been replaced before using forward().'
        )

class ZeroActivation(Activation):
    """Represents an activation that is set to 0 (functionally disconnecting the KAN's Directed Acyclic
    Graph between two nodes). This can be used for pruning or for modifying the desired DAG shape if
    information is known about it ahead of time.

    For ZeroActivation, the message and status return values of forward() are always both None
    
    Attributes:
        lb, ub: Lower and upper bound for plotting purposes only (that is, these values do not affect
        the actual function value)
    """

    def __init__(self, bounds=(0,1)):
        """
        Args:
            bounds: 
        """
        super().__init__()
        self.lb = bounds[0]
        self.ub = bounds[1]

    def get_plot_bounds(self):
        return (self.lb, self.ub)

    def forward(self, x, messages):
        return torch.zeros_like(x), None, None