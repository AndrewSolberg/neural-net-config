Neural Network Designer v6
============================

New in v6: trained parameter inspection
---------------------------------------
After a training run completes—or after you stop it—the "View parameters"
button becomes available. It is also enabled after loading a saved model.

The Parameters tab lets you:

- Select any connection between adjacent layers.
- Switch between its weight matrix and bias vector.
- Browse large matrices in row and column pages.
- See the matrix shape and parameter count.
- See minimum, maximum, mean, standard deviation, and L2 norm.
- Export every weight and bias in the network to a CSV file.

How to interpret the table
--------------------------
For a weight matrix:

- Each row represents a neuron in the source layer.
- Each column represents a neuron in the destination layer.
- The value at row i and column j is the weight from source neuron i
  to destination neuron j.

For biases:

- Each displayed value belongs to one destination neuron.
- The bias is added to that neuron's weighted input before activation.

Running the program
-------------------
Install NumPy:

    py -m pip install numpy

Run:

    py neural_network_designer_v6.py

On macOS or Linux, replace "py" with "python3" when appropriate.

Other major capabilities
------------------------
- Unified network architecture input, such as 1, 32, 32, 1.
- Regression, function identification, binary classification, and
  multiclass classification.
- Linear and Softmax output activations.
- Function generation and true-versus-predicted curve display.
- Pause/resume training with editable epochs, learning rate, batch size,
  and validation fraction.
- Live training and validation loss curves.
- Model saving and loading.
- Fullscreen startup; Escape exits fullscreen and F11 toggles it.
