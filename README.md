# MNIST-C

**A feed-forward neural network written from scratch in pure C**
Personal project · Educational

A standalone neural network that classifies handwritten digits from the MNIST dataset. It uses only the C standard
library and OpenMP. It has no machine learning library: data loading, forward propagation, backpropagation and
evaluation are all written by hand. The goal is to show how a neural network works at a low level.

The author reports **98.49 %** test accuracy with the default settings. This number was not re-run when this README
was written, and it varies between runs because of random weight initialization.

## Architecture

| Part | Choice |
|---|---|
| Input | 784 neurons (28 × 28 pixels, flattened and scaled to 0–1) |
| Hidden layer | 256 neurons, ReLU (set by `hiddenLayer`) |
| Output layer | 10 neurons, Sigmoid |
| Training | Stochastic gradient descent, one sample per update |
| Initialization | He for the ReLU layer, Xavier-like for the output layer |
| Parallelism | OpenMP on forward pass, backward pass and weight updates |

### Adaptive learning rate

The learning rate is multiplied by `gamma` (0.9) only when training stalls, judged by test accuracy per epoch:

- Epochs 1–10: the rate decays if accuracy gains fewer than 5 correct predictions over the previous epoch.
- Epochs 11 and later: the threshold is 2 correct predictions.

### Weight checkpointing

After every epoch in which accuracy improves, the weights and biases are copied to backup arrays. If accuracy drops, the
weights are restored from the last best checkpoint before training continues.

## Hyperparameters

Set at the top of `mnsit/mnsit.c` and applied at compile time:

```c
float learningRate = 0.07;
#define epoch 25
#define gamma 0.9
#define hiddenLayer 256
```

## Running it

Download the four MNIST files from [Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) and put them in the
directory you run the program from:

- `train-images.idx3-ubyte` (60,000 images)
- `train-labels.idx1-ubyte`
- `t10k-images.idx3-ubyte` (10,000 images)
- `t10k-labels.idx1-ubyte`

Build and run on Linux:

```sh
cd mnsit
gcc mnsit.c requirements.c -o mnsit -lm -fopenmp -O3 -ffast-math -march=native
./mnsit
```

The program prints the learning rate at the start of each epoch and progress every 10,000 samples. It evaluates on the
full test set after each epoch. At the end it shows the last 10 test images (9990–9999) with the predicted class, the
true label and the 10 output probabilities.

## Code structure

```
mnsit/
├── mnsit.c          # main program: training loop, final test, main()
├── requirements.h   # activation functions (static inline) and prototypes
└── requirements.c   # weight and bias init, array zeroing, MNIST file readers
```

Function names are in Turkish (for example `egitimAlgoritmasi` is the training loop and `goruntuOkuma` reads images).
The main ones:

| Function | File | Role |
|---|---|---|
| `egitimAlgoritmasi()` | `mnsit.c` | Full training loop, learning rate decay, rollback, evaluation |
| `sonTestAlgoritmasi()` | `mnsit.c` | Prints the last 10 test predictions |
| `agirlikDoldurma` | `requirements.c` | He weight initialization |
| `biasDoldurma`, `diziSifirlama`, `matrisSifirlama` | `requirements.c` | Zero-fill biases, arrays and matrices |
| `goruntuOkuma`, `etiketOkuma` | `requirements.c` | Read and normalize MNIST images and labels |

## Limitations

- The accuracy used for the learning rate and checkpoint decisions is measured on the **test set**. A separate
  validation set would give a fairer estimate of generalization.
- Updates are made per sample. There is no mini-batching, no Adam and no cross-entropy loss.
- The trained weights are not saved to disk.

## Possible improvements

- Mini-batch gradient descent and optimizers such as Adam or RMSprop
- A validation set with early stopping
- Cross-entropy loss and a confusion matrix
- Saving and loading trained weights
- Data augmentation

## Built with

C (standard library) and OpenMP.

## License

GPL-2.0. See [`LICENSE`](LICENSE).
