[Disclaimer, while this was written as a python library, it has not been registered as a python library due to being still a prototype. Feel free to use this code as you see fit.]

# Guide to `kantorch`

This library is designed to allow the design and training of arbitrary Kolmogorov-Arnold Networks (hereafter referred to as KANs). It is intended to be a more general version of the `pykan` library.

A KAN (represented by the `KAN` class) consists of a series of KAN layers (an individual layer can be represented by `KAN`, but does not have a separate explicit representation in `kantorch`). Each layer has some number of input dimensions and some number of output dimensions. Each input-output pair has an **activation function** (a continuous function $\mathbb{R}\to\mathbb{R}$, represented by the `Activation` class), which acts elementwise on all inputs (allowing for batching). The final value of each component of the output is the sum of all the activation functions that feed into that specific component. Where training an MLP involves determining the linear transformation weights, training a KAN involves learning the activation functions themselves (for more details, see the `kantorch.Activation` section).

A KAN's "shape" is the sequence of representation sizes. For example, a KAN with shape [2, 5, 1] has two "layers":
* The first layer takes 2 inputs and returns 5 intermediate values. There are 10 input-output pairs, and thus 10 activation functions $\phi_{i,j}(x)$ between these pairs. By convention, we index the inputs by $i$ and index the outputs by $j$ (using 0-indexing), and index the layers by $l$, making this the $l=0$-th layer.
* The second layer ($l=1$) takes 5 inputs and returns 1 value (which is the output of the network).

For any layer, if $\mathbf{x}$ is the vector of inputs (size $n$), the $j$-th output is equal to
$$\sum_{i=0}^{n-1}\phi_{i,j}(x_i)$$
That is, each input is passed through the activation function correspoding to that input and the target output index, then the results are summed.

An alternative way of conceiving of KANs is that they are Directed Acyclic Graphs, where each edge stores an activation function. A forward pass of the KAN involves passing signals from the input nodes to the output nodes, where signals are aggregated at each node by addition.

More information about KANs can be found in the [original paper on KANs](https://arxiv.org/abs/2404.19756).

## Differences from `pykan`
The original `pykan` library restricted activation functions to a B-spline basis augmented by a single baseline function, and did not allow restrictions on the coefficients. The purpose of `kantorch` is to be arbitrarily generalizable in how the activation functions are parameterized while still providing as much pre-built functionality as possible.

In particular, we aim to preserve the following features from `pykan` as much as possible:
* The user can easily use a B-spline basis, plus other fixed basis functions
* [Not implemented as of this writing:] If the user chooses to parameterize their activation function as a linear combiation of some basis functions, that `Activation` can be quickly fit to mimic another `Activation` or a dataset by using least-squares fitting (via `numpy.linalg.lstsq()`)
* The user can easily create and work with fully-connected KANs
* The user can impose sparsity regularization and perform pruning on KANs
* [Not implemented as of this writing:] `Activation`s in KANs can be replaced with fixed symbolic functions (either manually or by automatic detection)
* Both KANs and individual activation functions can be visualized with a simple method call.

In addition, we add these features:
* Additional common basis sets, including an I-spline basis
* Complete freedom to parameterize activation functions however the user wishes
* The ability to enforce constraints on the coefficients used to define activation functions
* The ability to quickly invoke these constraints and perform other operations on activations from the level of the `KAN` class without explicitly indexing into the stored `Activation`s.

(Note 1: `kantorch` does not natively support the construction of arbitrary DAG structures for KANs. While this is more general in theory, in practice this generality is not needed, and can be mimicked by directly calling individual `Activation` modules or by setting some activations in a fully-connected `KAN` to `ZeroActivation`.)

(Note 2: Currently, the `KAN` class only supports sum aggregation, based on the original Kolmogorov-Arnold Theorem. However, support for other aggregations (e.g. mean, multiplication) may be added in future.)

## Summary of Core Classes
`kantorch.KAN`:
* Represents a fully-connected, multilayer `KAN` network.
* Each edge (i.e. each input-output pair in each layer) stores an `Activation` instance.
* Subclasses `torch.nn.Module`.
* `forward()` executes the logic required to traverse the graph, applying the correct `Activation`s, and aggregating the results at each node, treating all dimensions except the final one as batch dimensions.
* `forward()` is also designed to expect, aggregate, and return "by-products" of the forward pass, and is designed to expect, aggregate, and pass on "messages" to subsequent `Activation`s in the network. These two capabilities make it easy to impose sparsity regularization or perform other operations
* Provides a set of methods to directly make, set, or perform arbitrary operations on the stored `Activations` without directly indexing into the underlying storage
    * These methods can either use indexing (using the `l,i,j` convention), or can use "tags" to do operations at all positions with a specified tag
    * Provides a set of methods to efficiently manipulate tags by indexing and at common granularities (by level/input/output)

`kantorch.Activation`:
* Represents an individual activation function.
* Is a template class. **Most of the flexibility of the `kantorch` package comes from the user's abilty to define custom `Activation`s**
* Subclasses `torch.nn.Module`.
* `forward()` should act elementwise on inputs. It can also support a second "messages" argument (additional information from the `Activation`s that fed into its input node). Its return value can include further messages to pass on and by-products to be saved and returned in bulk from a containing `KAN`'s forward pass.
* Enforcing restrictions on the activation functions is made easy through several possible methods:
    * You can choose how you build your activation function (a linear combination of basis functions is the most common).
    * You can define parameters in terms of other parameters (e.g. forcing coefficients of a basis to sum to 1 by computing the last coefficient as 1 minus the sum of the others before performing the linear combination)
    * You can define a method that is intended to correct any violated restrictions, useful after gradient steps or any other change to the parameters.
    * You can return regularization terms (or the information needed to compute regularization terms) during `forward()`, which are bundled and returned automatically by a containing `KAN`.
* Special built-in subclasses include:
    * `NullActivation`: Used for activations in a `KAN` that have not yet been initialized
    * `ZeroActivation`: Used for activations in a `KAN` that have been zeroed out.

`kantorch.FunctionList`:
* Abstract class that represents a specific collection of basis functions.
* Subclasses `nn.Module`.
* `forward()` should return the input evaluated elementwise on each individual basis function
* As a template class, the user is free to define their own instances as needed, but unlike for `Activation`s, the built-in `FunctionList` subclasses are usually sufficient.
* Built-in `FunctionList` subclasses include one for the constant function and for a user-specified arbitrary specific function, as well as ones for B-splines and I-splines.

## Summary of submodule `irt_utils`
`LabelIndexMap`:
* Represents a mapping between respondent labels (which can be any hashable object) and respondent indexes.
* Does <u>not</u> subclass `nn.Module`.
* `add_labels()` takes a list of labels and adds them to the index.
* Can map labels to indexes or indexes to labels via `labels_to_indices()` and `indices_to_labels()`, respectively.
* `save()` and `load()` allow you to create the mapping during preprocessing of data and save both the preprocessed data (with indices) and the map that allows you to convert the indices back to labels later.
* Should be used only in pre-/post-processing, not inside the body of the training loop.

`IndexParameterMap`:
* Represents a mapping between respondent indices and (learnable) respondent parameters as a 2d `torch.Parameter`, where the first dimension is the index dimension and the second dimension is the parameters dimension.
* Subclasses `nn.Module`.
* `forward()` takes a tensor of indices and uses it to index into the stored tensor of parameters, with the returned tensor having 1 more dimension than the input index tensor.

`BinaryIRTSimulator`:
* Given a response function, a set of item parameters, and a set of respondent parameters, can create a simulated dataset of binary data.
* The simulator is also capable of saving datasets to a specified folder and retrieving those instead of generating new data in order to enable consistent testing.

## Additional Notes:

As currently implemented, a single KAN layer with $h_1$ inputs and $h_2$ outputs must sequentially execute $h_1\cdot h_2$ separate `Activation.__call__()/.forward()` operations, leading to slow forward (and backward) passes even if the individual activation functions are parallelized. In production-ready scenarios, similar activation functions are usually used for the entire layer, and thus can be fully parallelized instead of each edge of the KAN being sequentially computed. If you find yourself needing a speedup, a search on Gemini finds that you may consider either `torch.compile()` or setting up your `Activation` subclass to instead set up parallel lazy execution.

I had originally developed this code in conjunction with a project: learning the human vision response function from raw data, without any other _a priori_ knowledge about the respondents' ability to see. In particular, this involved learning the respondent inputs alongside the function during training.

I did not manage to find a satisfactorily stable `Activation` parameterization for this task, but believe that ongoing active consideration of new parameterization methods may be able to fill in this gap.