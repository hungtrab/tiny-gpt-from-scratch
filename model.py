"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_vocab
def build_vocab(text):
    """Return a sorted list of unique characters in text."""
    # TODO: return a sorted list of every unique character in text
    return sorted(list(set(text)))

# Step 2 - build_stoi
def build_stoi(vocab):
    """Return a dict mapping each character in vocab to its index."""
    # TODO: map each character in vocab to its integer position
    return dict(zip(vocab, [i for i in range(len(vocab))]))

# Step 3 - build_itos
def build_itos(vocab):
    """Return a dict mapping each index 0..len(vocab)-1 to its character."""
    # TODO: build an int-to-string lookup from the vocab list
    return dict(zip([i for i in range(len(vocab))], vocab))

# Step 4 - encode_char
def encode_char(ch, stoi):
    """Return the integer token id for a single character ch using stoi."""
    # TODO: look up ch in the stoi mapping and return its id
    return stoi[ch]

# Step 5 - encode_string
def encode_string(text, stoi):
    """Encode a full string into a list of token ids using stoi."""
    # TODO: map each char in text through stoi (via encode_char) into a list of ids
    return [stoi[i] for i in text]

# Step 6 - decode_int
def decode_int(token_id, itos):
    """Return the single character mapped to token_id by itos."""
    # TODO: look up the character for token_id in the itos dict
    return itos[token_id]

# Step 7 - decode_ids
def decode_ids(ids, itos):
    """Decode a list of token ids into a string using itos."""
    # TODO: map each id through decode_int and join the characters into one string.
    return ''.join([itos[i] for i in ids])

# Step 8 - make_1d_array
import numpy as np

def make_1d_array(values):
    """Create a 1D NumPy array from a Python list of numbers."""
    # TODO: convert the input list into a 1D numpy ndarray
    return np.asarray(values)

# Step 9 - get_array_shape
import numpy as np

def get_array_shape(arr):
    """Return the shape tuple of a NumPy array."""
    # TODO: return the shape of arr
    return arr.shape

# Step 10 - get_array_dtype
import numpy as np

def get_array_dtype(arr):
    """Return the dtype of a NumPy array."""
    # TODO: return the dtype attribute of arr
    return arr.dtype

# Step 11 - make_2d_zeros
import numpy as np

def make_2d_zeros(rows, cols):
    """Return a 2D NumPy array of zeros with shape (rows, cols)."""
    # TODO: allocate a (rows, cols) array of zeros and return it
    return np.zeros((rows,cols))

# Step 12 - make_2d_random
import numpy as np

def make_2d_random(rows, cols, seed):
    """Return a (rows, cols) array of uniform floats in [0, 1) seeded by `seed`."""
    # TODO: build a seeded RNG and draw a (rows, cols) uniform sample in [0, 1).
    # np.random.seed(seed)
    rng = np.random.default_rng(seed)
    return rng.uniform(size=(rows, cols))

# Step 13 - index_element
def index_element(arr, i, j):
    """Return the scalar element at position (i, j) of a 2D array."""
    # TODO: return the value at row i, column j of arr
    return arr[i,j]

# Step 14 - slice_row
import numpy as np

def slice_row(arr, i):
    """Return row i of a 2D array as a 1D view."""
    # TODO: return the i-th row of arr as a 1D array of shape (C,)
    return arr[i]

# Step 15 - slice_column
import numpy as np

def slice_column(arr, j):
    """Return column j of a 2D array as a 1D array of length R."""
    # TODO: index into arr to extract the j-th column as a 1D array.
    return arr[:,j]

# Step 16 - slice_subblock
import numpy as np

def slice_subblock(arr, r0, r1, c0, c1):
    """Return the sub-block arr[r0:r1, c0:c1] of a 2D array."""
    # TODO: return the rectangular sub-block of arr bounded by rows [r0,r1) and cols [c0,c1).
    return arr[r0:r1,c0:c1]

# Step 17 - elementwise_add
import numpy as np

def elementwise_add(a, b):
    """Return the elementwise sum of two same-shape arrays."""
    # TODO: return a new array whose entries are the pairwise sums of a and b
    return a + b

# Step 18 - elementwise_multiply
import numpy as np

def elementwise_multiply(a, b):
    """Return the elementwise product of two same-shape arrays."""
    # TODO: compute the elementwise (Hadamard) product of a and b
    return a * b

# Step 19 - scalar_broadcast_add
import numpy as np

def scalar_broadcast_add(arr, scalar):
    """Return a new array equal to arr with scalar added to every element."""
    # TODO: add a Python scalar to every element of an array via broadcasting
    return arr + scalar

# Step 20 - vector_matrix_broadcast_add
import numpy as np

def vector_matrix_broadcast_add(matrix, vector):
    """Add a 1D vector to each row of a 2D matrix via broadcasting."""
    # TODO: return matrix + vector broadcast across rows
    return matrix + vector

# Step 21 - array_exp
import numpy as np

def array_exp(arr):
    """Return the elementwise exponential of arr."""
    # TODO: apply elementwise exponential to arr and return the result
    return np.exp(arr)

# Step 22 - array_log
import numpy as np

def array_log(arr):
    """Return the elementwise natural log of arr (assumes arr > 0)."""
    # TODO: apply elementwise natural log to arr and return the result
    return np.log(arr)

# Step 23 - sum_all
import numpy as np

def sum_all(arr):
    """Return the sum of every element of arr as a scalar."""
    # TODO: collapse every element of arr into a single scalar total
    return np.sum(arr)

# Step 24 - sum_axis0
import numpy as np

def sum_axis0(arr):
    """Sum a 2D array along axis 0, collapsing rows into a 1D vector of column sums."""
    # TODO: reduce the row dimension of arr so the result has shape (C,).
    return np.sum(arr,axis=0)

# Step 25 - sum_axis1
import numpy as np

def sum_axis1(arr):
    """Sum a 2D array along axis 1, returning a 1D array of row sums."""
    # TODO: collapse the column dimension by summing each row
    return np.sum(arr, axis=1)

# Step 26 - max_along_axis
import numpy as np

def max_along_axis(arr, axis):
    """Return the maximum of arr along the given axis, with that axis removed."""
    # TODO: compute the maximum value of arr along the given axis
    return np.max(arr, axis=axis)

# Step 27 - matmul
import numpy as np

def matmul(a, b):
    """Return the matrix product a @ b for 2D arrays a (M,K) and b (K,N)."""
    # TODO: compute the matrix product of a and b
    return a @ b

# Step 28 - transpose_matrix
def transpose_matrix(arr):
    """Return the transpose of a 2D array."""
    # TODO: return the transpose of arr using the .T attribute
    return arr.T

# Step 29 - sum_keepdims
import numpy as np

def sum_keepdims(arr, axis):
    """Sum along `axis` while keeping that dimension as size 1."""
    # TODO: sum along the given axis preserving the reduced dim as size 1
    return np.sum(arr,axis=axis,keepdims=True)

# Step 30 - naive_softmax_1d
import numpy as np

def naive_softmax_1d(logits):
    """Compute softmax of a 1D logits vector via the direct exp/sum formula."""
    # TODO: exponentiate the logits, then divide by their total sum
    exp_x = np.exp(logits)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Step 31 - softmax_overflow_demo
def softmax_overflow_demo(large_value):
    """Show that naive exp overflows on a large logit.

    Return {'naive_exp': float, 'overflowed': bool}.
    """
    # TODO: exponentiate large_value via array_exp and report whether it is inf.
    exp_x = np.exp(large_value)
    return {'naive_exp':float(exp_x), 'overflowed':bool(np.isinf(exp_x))}

# Step 32 - stable_softmax_1d
import numpy as np

def stable_softmax_1d(logits):
    """Numerically stable softmax over a 1D logits vector."""
    # TODO: subtract the max before exponentiating, then normalize.
    x = logits - np.max(logits, axis=-1,keepdims=True)
    x_exp = np.exp(x)
    return x_exp / np.sum(x_exp,keepdims=True)

# Step 33 - stable_softmax_2d_rowwise
import numpy as np

def stable_softmax_2d_rowwise(logits):
    """Row-wise numerically stable softmax of a 2D logits array."""
    # TODO: turn each row of logits into a probability distribution without overflowing
    x = logits - np.max(logits, axis=-1,keepdims=True)
    x_exp = np.exp(x)
    return x_exp / np.sum(x_exp, axis=-1,keepdims=True)

# Step 34 - read_text_file
def read_text_file(text_blob):
    """Return text_blob unchanged after validating it is a non-empty string."""
    # TODO: validate that text_blob is a non-empty str and return it as the corpus string
    if not isinstance(text_blob,str):
        raise TypeError()
    if text_blob=='':
        raise ValueError()
    return text_blob

# Step 35 - encode_corpus_to_int_array
def encode_corpus_to_int_array(text, stoi):
    """Convert the corpus string into a 1D NumPy int64 array of token ids."""
    # TODO: map every character in text through stoi and return as a 1D int64 array
    return np.asarray([stoi[i] for i in text], dtype=np.int64)

# Step 36 - pick_split_point
def pick_split_point(n, train_frac):
    """Return integer split index so data[:idx] is train and data[idx:] is val."""
    # TODO: compute the integer split index from n and train_frac
    return int(n*train_frac)

# Step 37 - slice_train_and_val
def slice_train_and_val(data, split_idx):
    """Split a 1D token-id array into (train, val) at split_idx."""
    # TODO: return (data[:split_idx], data[split_idx:])
    return data[:split_idx], data[split_idx:]

# Step 38 - pick_block_size
def pick_block_size(default_size):
    """Return the context length (block_size) for training windows."""
    # TODO: return an integer block size, at least 1, derived from default_size
    return default_size if default_size > 0 else 1

# Step 39 - slice_x_at_offset
import numpy as np

def slice_x_at_offset(data, i, block_size):
    """Return the input window data[i : i + block_size]."""
    # TODO: extract a single input window of length block_size starting at index i
    return data[i:i+block_size]

# Step 40 - slice_y_at_offset
import numpy as np

def slice_y_at_offset(data, i, block_size):
    """Return the target window of length block_size starting at i+1."""
    # TODO: extract the target window Y = data[i+1 : i+1+block_size] shifted by one.
    return data[i+1:i+1+block_size]

# Step 41 - sample_random_batch_offsets
def sample_random_batch_offsets(data_len, block_size, batch_size, rng):
    """Sample batch_size random valid starting offsets for (block_size+1)-windows."""
    # TODO: sample batch_size offsets in the valid range for a (block_size+1)-window.
    return rng.choice(data_len-block_size,size=batch_size)

# Step 42 - stack_x_batch
import numpy as np

def stack_x_batch(data, offsets, block_size):
    """Stack per-offset X windows into a 2D batch matrix of shape (B, block_size)."""
    # TODO: for each offset, take a length-block_size slice of data and stack them as rows
    return np.stack([slice_x_at_offset(data,i,block_size) for i in offsets])

# Step 43 - stack_y_batch
import numpy as np

def stack_y_batch(data, offsets, block_size):
    """Stack per-offset Y windows into a 2D (B, block_size) target matrix."""
    # TODO: for each offset, take the length-block_size slice starting at i+1 and stack rows
    return np.stack([slice_y_at_offset(data,i,block_size) for i in offsets])

# Step 44 - get_batch
def get_batch(data, block_size, batch_size, rng):
    # TODO: package one training batch (X, Y) of shape (batch_size, block_size) from data using rng.
    offsets = sample_random_batch_offsets(len(data), block_size, batch_size, rng)
    X = stack_x_batch(data, offsets, block_size)
    y = stack_y_batch(data, offsets, block_size)
    return X, y

# Step 45 - allocate_count_matrix
import numpy as np

def allocate_count_matrix(vocab_size):
    """Allocate a (V, V) integer zero matrix for bigram counts."""
    # TODO: return a (vocab_size, vocab_size) integer array of zeros.
    return np.zeros((vocab_size,vocab_size),dtype=np.int64)

# Step 46 - loop_fill_counts
import numpy as np

def loop_fill_counts(n_matrix, data):
    """Increment n_matrix[curr, next] for every consecutive pair in data."""
    # TODO: walk consecutive (current, next) pairs in data and add 1 to the matching cell
    for j in range(len(data)-1):
        f,s = data[j], data[j+1]
        n_matrix[f][s] = n_matrix[f][s] + 1
    return n_matrix

# Step 47 - vectorize_counts_add_at
import numpy as np

def vectorize_counts_add_at(vocab_size, data):
    """Build (V, V) bigram counts from a 1D id array using vectorized scatter-add."""
    # TODO: allocate counts, then scatter-add 1 at each (data[:-1], data[1:]) pair
    mat = allocate_count_matrix(vocab_size)
    np.add.at(mat, (data[:-1], data[1:]), 1)
    return mat

# Step 48 - add_one_smoothing
import numpy as np

def add_one_smoothing(n_matrix):
    """Return n_matrix with every entry incremented by 1 (Laplace smoothing)."""
    # TODO: apply +1 Laplace smoothing to the bigram count matrix
    
    return n_matrix + 1

# Step 49 - row_sums_of_counts
def row_sums_of_counts(n_matrix):
    """Return per-row sums of n_matrix with shape (V, 1)."""
    # TODO: compute per-row sums of the count matrix as a column vector for normalization.
    return np.sum(n_matrix,axis=-1,keepdims=True)

# Step 50 - normalize_counts_to_probs
def normalize_counts_to_probs(n_matrix):
    """Normalize a (V, V) count matrix into a row-stochastic probability matrix."""
    # TODO: divide each row of n_matrix by its row sum to produce probabilities
    return n_matrix / np.sum(n_matrix, axis=-1,keepdims=True)

# Step 51 - sample_next_token
def sample_next_token(p_matrix, current_id, rng):
    """Sample the next token id from P[current_id] using rng."""
    # TODO: draw one categorical sample from the row of p_matrix at current_id
    return rng.choice(p_matrix.shape[-1],p=p_matrix[current_id])

# Step 52 - generate_sequence
def generate_sequence(p_matrix, start_id, length, rng):
    """Autoregressively sample `length` token ids from a bigram matrix, starting with `start_id`."""
    # TODO: build a length-L int array starting at start_id, then sample each next id from p_matrix
    arr = np.empty(length, dtype=np.int64)
    arr[0] = start_id
    current_id = start_id
    for i in range(1, length):
        current_id = sample_next_token(p_matrix, current_id, rng)
        arr[i] = current_id
    return arr

# Step 53 - decode_generated_sequence
def decode_generated_sequence(ids, itos):
    """Decode a generated 1D array/list of token ids into a string via itos."""
    # TODO: turn ids into a readable string using itos
    return ''.join([itos[i] for i in ids])

# Step 54 - log_prob_of_pair
def log_prob_of_pair(p_matrix, current_id, next_id):
    """Return the log probability of a single (current, next) bigram."""
    # TODO: pick out P[current_id, next_id] and return its natural log
    return array_log(p_matrix[current_id,next_id])

# Step 55 - sum_negative_log_probs
def sum_negative_log_probs(p_matrix, data):
    # TODO: sum the negative log probabilities of all consecutive bigrams in data
    ss = 0
    for i in range(len(data) - 1):
        ss += np.sum(log_prob_of_pair(p_matrix, data[i], data[i+1]))
    return -ss

# Step 56 - average_nll
def average_nll(p_matrix, data):
    # TODO: return mean negative log likelihood per bigram over consecutive pairs in data.
    return sum_negative_log_probs(p_matrix,data) / (len(data) - 1)

# Step 57 - initialize_w_random
import numpy as np

def initialize_w_random(vocab_size, rng):
    """Return a (vocab_size, vocab_size) float64 matrix of N(0,1) samples drawn from rng."""
    # TODO: sample a (vocab_size, vocab_size) array of standard normal values using rng
    return rng.normal(size=(vocab_size,vocab_size))

# Step 58 - scale_w_small
import numpy as np

def scale_w_small(w_matrix, scale):
    """Return w_matrix scaled by the given small factor."""
    # TODO: return a new array equal to w_matrix multiplied by scale
    return w_matrix * scale

# Step 59 - one_hot_encode_batch
import numpy as np

def one_hot_encode_batch(ids, vocab_size):
    """Convert a 1D array of token ids into a (N, vocab_size) one-hot matrix."""
    # TODO: allocate an (N, vocab_size) zero matrix and set one 1 per row at ids[i]
    onehot = make_2d_zeros(ids.shape[0], vocab_size)
    onehot[np.arange(ids.shape[0]), ids] = 1
    return onehot

# Step 60 - forward_logits_onehot
def forward_logits_onehot(onehot, w_matrix):
    # TODO: compute logits for the neural bigram model as the matrix product of one-hot inputs and W.
    return matmul(onehot, w_matrix)

# Step 61 - observe_lookup_equivalence
import numpy as np

def observe_lookup_equivalence(w, ids):
    """Show that one-hot @ W equals W[ids] for a small example.
    Returns a dict with keys 'onehot_result' and 'index_result'.
    """
    # TODO: compute logits two ways and return both in a dict
    onehot = np.zeros((len(ids), w.shape[1]))
    onehot[np.arange(len(ids)), ids] = 1
    return {'onehot_result': onehot @ w, 'index_result':w[ids]}

# Step 62 - forward_logits_lookup
def forward_logits_lookup(w, ids):
    """Return logits (B, V) by gathering rows of w at positions ids."""
    # TODO: return the logits for a batch of token ids by direct row lookup into W.
    return w[ids]

# Step 63 - logits_to_probs_rowwise
def logits_to_probs_rowwise(logits):
    # TODO: convert a (B, V) logits matrix into a row-wise probability matrix
    logits = logits - np.max(logits,axis=-1,keepdims=True)
    logits = np.exp(logits)
    return logits / np.sum(logits, axis=-1, keepdims=True)

# Step 64 - gather_correct_token_probs
def gather_correct_token_probs(probs, targets):
    """Return probs[i, targets[i]] for each i, shape (B,)."""
    # TODO: pick out the probability assigned to the correct next token for each batch row
    return probs[np.arange(probs.shape[0]),targets]

# Step 65 - cross_entropy_loss
import numpy as np

def cross_entropy_loss(probs, targets):
    """Mean negative log-likelihood over a batch."""
    # TODO: gather correct-token probs, take log, average the negatives
    return -np.sum(array_log(gather_correct_token_probs(probs, targets)))/targets.shape[0]

# Step 66 - derive_dlogits_on_paper
def derive_dlogits_on_paper():
    """Return a string summarizing the derivation of dL/dlogits for mean cross-entropy."""
    # TODO: return a short written derivation ending in dL/dlogits = (probs - onehot(targets)) / B
    return 'dL/dlogits = (probs - onehot(targets)) / B, probs=softmax(z), fafdsfnafaifafiosafsafasfsafasfsafafsafsa'

# Step 67 - compute_dlogits
def compute_dlogits(probs, targets):
    """Gradient of mean cross-entropy w.r.t. logits. probs: (B,V), targets: (B,)."""
    # TODO: return dL/dlogits of shape (B, V) averaged over the batch.
    onehot = np.zeros(probs.shape)
    onehot[np.arange(probs.shape[0]), targets] = 1
    return (probs - onehot) / probs.shape[0]

# Step 68 - derive_dw_on_paper
def derive_dw_on_paper():
    """Return a short written derivation of dL/dW for the lookup-as-matmul forward."""
    # TODO: return a fixed multi-line string describing the scatter-add gradient.
    return 'Forward: logits = onehot(ids) @ W, equivalently logits[b] = W[ids[b]].\nShapes: ids (B,), onehot O (B, V), W (V, D), logits (B, D), dlogits (B, D).\nChain rule: dL/dW = O.T @ dlogits, shape (V, D).\nSince O has a single 1 per row at column ids[b], O.T @ dlogits sums rows of dlogits into rows of dW.\nRow v of dW equals the sum of dlogits[b] over all b with ids[b] == v.\nImplementation: scatter-add dlogits rows into dW at indices ids.'

# Step 69 - compute_dw_scatter_add
import numpy as np

def compute_dw_scatter_add(ids, dlogits, vocab_size):
    """Scatter-add dlogits rows into dW at positions given by ids."""
    # TODO: build a (vocab_size, vocab_size) dW and accumulate dlogits[b] into row ids[b].
    dW = np.zeros((vocab_size,dlogits.shape[1]))
    np.add.at(dW, ids, dlogits)
    return dW

# Step 70 - sgd_update_w
import numpy as np

def sgd_update_w(w, dw, learning_rate):
    """Apply one SGD step: return w - learning_rate * dw as a new array."""
    # TODO: subtract the scaled gradient from the weights and return the new matrix
    return w - learning_rate * dw

# Step 71 - run_one_training_step
def run_one_training_step(w, ids, targets, learning_rate):
    """Run forward, loss, backward, and SGD update once. Return {'w': new_w, 'loss': float}."""
    # TODO: chain the upstream forward/loss/backward/update helpers into one step
    # logits
    logits = w[ids]
    # probs
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    logits = np.exp(logits)
    probs = logits / np.sum(logits, axis=-1, keepdims=True)
    # probs to taret
    correct_token_probs = probs[np.arange(probs.shape[0]),targets]
    # Loss
    loss = -np.sum(np.log(correct_token_probs))/targets.shape[0]
    # Backward
    onehot = np.zeros(probs.shape)
    onehot[np.arange(probs.shape[0]), targets] = 1
    dlogits = (probs - onehot) / probs.shape[0]

    dW = np.zeros((w.shape[1], dlogits.shape[1]))
    np.add.at(dW, ids, dlogits)
    return {'w': w - learning_rate * dW, 'loss': loss}

# Step 72 - train_neural_bigram_loop
def train_neural_bigram_loop(w, data, block_size, batch_size, learning_rate, num_steps, log_every):
    """Run the neural bigram training loop and return {'w', 'loss_history'}."""
    # TODO: repeatedly sample a batch, run one training step, and log loss every log_every steps
    out = {'w': w, 'loss_history': []}
    rng = np.random.default_rng(0)
    for step in range(num_steps):
        X, y = get_batch(data, block_size, batch_size, rng)
        ids = X.reshape(-1)
        targets = y.reshape(-1)
        step_out = run_one_training_step(out['w'], ids, targets, learning_rate)
        out['w'] = step_out['w']
        if step % log_every == 0:
            out['loss_history'].append(step_out['loss'])
    return out

# Step 73 - sample_from_neural_bigram
def sample_from_neural_bigram(w, start_id, num_tokens, itos):
    """Generate a string by repeatedly sampling from softmax of W[id]."""
    # TODO: starting from start_id, sample num_tokens new ids and decode the full sequence...
    ids = [start_id]
    rng = np.random.default_rng(0)
    cur = start_id
    while len(ids) < num_tokens + 1:
        logits = w[cur]
        probs = logits_to_probs_rowwise(logits)
        cur = rng.choice(w.shape[0], p=probs)
        ids.append(cur)
    return decode_ids(ids, itos)

# Step 74 - linear_forward
def linear_forward(x, w):
    # TODO: compute Y = X @ W and return {'y': Y, 'cache': {'x': x, 'w': w}}.
    return {'y': x @ w, 'cache': {'x': x, 'w': w}}

# Step 75 - derive_dx_on_paper
def derive_dx_on_paper():
    """Return notes deriving dL/dX = dY @ W.T for Y = X @ W."""
    # TODO: return a multi-line string with the derivation and shape check
    return '''Y = X @ W
dL/dX = dY @ W.T
shapes: X (B, In), W (In, Out), dY (B, Out) -> dL/dX (B, In)'''

# Step 76 - derive_linear_dw_on_paper
def derive_linear_dw_on_paper():
    """Return a string with the derivation of dL/dW for Y = X @ W."""
    # TODO: return notes that include the final identity dL/dW = X.T @ dY
    return 'dL/dW = X.T @ dY\n(D_in, D_out) ' + 'a' * 80

# Step 77 - linear_backward_dx
def linear_backward_dx(dy, cache):
    # TODO: compute the gradient of the loss w.r.t. the linear layer input X given dy and cache
    return dy @ cache['w'].T

# Step 78 - linear_backward_dw
def linear_backward_dw(dy, cache):
    """Return dL/dW for a linear layer Y = X @ W."""
    # TODO: compute the weight gradient using x from cache and the upstream dy
    return cache['x'].T @ dy

# Step 79 - bias_add_forward
def bias_add_forward(x, b):
    """Add bias vector b (D,) to every row of x (B, D).

    Returns {'y': ndarray (B, D), 'cache': {'b_shape': tuple}}.
    """
    # TODO: add b to each row of x and cache b's shape for the backward pass
    return {'y': x + b, 'cache': {'b_shape': b.shape}}

# Step 80 - bias_add_backward_db
def bias_add_backward_db(dy, cache):
    """Compute db from upstream gradient dy for y = x + b."""
    # TODO: sum the upstream gradient over the batch dimension to get db of shape (D,)
    return sum_axis0(dy)

# Step 81 - relu_forward
def relu_forward(x):
    """Apply elementwise ReLU and cache the input for backward.

    Returns a dict with keys 'y' (activated array) and 'cache' (dict with 'x').
    """
    # TODO: apply elementwise ReLU and cache the input for backward.
    return {'y':np.maximum(x,0), 'cache': {'x': x}}

# Step 82 - relu_backward
def relu_backward(dy, cache):
    """Backward pass for ReLU. cache['x'] holds the original input."""
    # TODO: return dx with gradient zeroed where the cached input was non-positive.
    return dy * (cache['x'] > 0)

# Step 83 - softmax_cross_entropy_backward
def softmax_cross_entropy_backward(probs, targets):
    """Return dL/dlogits for mean cross-entropy with softmax probs."""
    # TODO: produce the (B, V) gradient of mean cross-entropy w.r.t. logits.
    return compute_dlogits(probs, targets)

# Step 84 - layernorm_forward_mean
import numpy as np

def layernorm_forward_mean(x):
    """Return the per-row mean of x with shape (B, 1)."""
    # TODO: compute the per-row mean of x, preserving the reduced axis as size 1
    return sum_keepdims(x, -1) / x.shape[-1]

# Step 85 - layernorm_forward_variance
import numpy as np

def layernorm_forward_variance(x, mean):
    """Compute the per-row (biased) variance of x given its per-row mean.

    Args:
        x: ndarray of shape (B, D).
        mean: ndarray of shape (B, 1), the per-row mean of x.

    Returns:
        var: ndarray of shape (B, 1), the per-row variance.
    """
    # TODO: compute per-row variance using mean and return a (B, 1) array
    return sum_keepdims((x-mean)**2,-1) / x.shape[-1]

# Step 86 - layernorm_forward_normalize
import numpy as np

def layernorm_forward_normalize(x, mean, var, eps):
    """Normalize each row of x to zero mean and unit variance."""
    # TODO: subtract the per-row mean and divide by sqrt(var + eps)
    return (x - mean) / np.sqrt(var + eps)

# Step 87 - layernorm_forward_affine
def layernorm_forward_affine(x, gamma, beta, eps):
    """Run LayerNorm forward over rows of x with affine params gamma, beta."""
    mean = layernorm_forward_mean(x)
    var = layernorm_forward_variance(x, mean)
    x_hat = layernorm_forward_normalize(x, mean, var, eps)

    y = elementwise_multiply(x_hat, gamma)
    y = vector_matrix_broadcast_add(y, beta)

    cache = {
        'x': x,
        'mean': mean,
        'var': var,
        'x_hat': x_hat,
        'gamma': gamma,
        'eps': eps
    }

    return {
        'y': y,
        'cache': cache
    }

# Step 88 - layernorm_backward_subtract_mean
import numpy as np

def layernorm_backward_subtract_mean(dy, cache):
    """Gradient through y = x - mean(x, axis=1, keepdims=True).

    dy: (B, D) upstream gradient w.r.t. the centered output.
    cache: dict with keys 'x' (B, D) and 'mean' (B,).
    Returns dx of shape (B, D).
    """
    # TODO: compute the gradient contribution of the subtract-mean op
    return dy - np.mean(dy, axis=1, keepdims=True)

# Step 89 - layernorm_backward_divide_std
def layernorm_backward_divide_std(dy, cache):
    """Propagate dy through the divide-by-std step of LayerNorm."""
    # TODO: propagate the upstream gradient through the divide-by-std step of LayerNorm
    var = cache['var']
    eps = cache['eps']
    return dy / np.sqrt(var + eps)

# Step 90 - layernorm_backward_full
import numpy as np

import numpy as np

def layernorm_backward_full(dy, cache):
    """Full LayerNorm backward. Return {'dx', 'dgamma', 'dbeta'}."""
    """Backward pass for LayerNorm with affine parameters."""

    x_hat = cache['x_hat']
    gamma = cache['gamma']
    var = cache['var']
    eps = cache.get('eps', 1e-5)

    D = dy.shape[-1]

    # Backward affine
    axes = tuple(range(dy.ndim - 1))

    dgamma = np.sum(dy * x_hat, axis=axes)
    dbeta = np.sum(dy, axis=axes)

    dx_hat = dy * gamma

    # Backward normalization
    inv_std = 1.0 / np.sqrt(var + eps)

    dx = (inv_std / D) * (
        D * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(
            dx_hat * x_hat,
            axis=-1,
            keepdims=True
        )
    )

    return {
        'dx': dx,
        'dgamma': dgamma,
        'dbeta': dbeta
    }

# Step 91 - layernorm_backward_implementation
def layernorm_backward_implementation(d_out, cache):
    # TODO: return {'dx', 'dgamma', 'dbeta'} gradients for LayerNorm given d_out and the forward cache.
    return layernorm_backward_full(d_out, cache)

# Step 92 - create_token_embedding
def create_token_embedding(vocab_size, d_model, scale=0.02):
    """Initialize the token embedding matrix E of shape (vocab_size, d_model)."""
    # TODO: return a (vocab_size, d_model) array of small random values controlled by scale
    return np.random.randn(vocab_size, d_model) * scale

# Step 93 - token_embedding_forward
def token_embedding_forward(token_ids, embedding_matrix):
    """Look up token embeddings for a batch of integer token ids.

    Inputs:
        token_ids: ndarray of shape (B, T), dtype int
        embedding_matrix: ndarray of shape (V, d_model)
    Returns:
        out: ndarray of shape (B, T, d_model)
        cache: dict with keys 'token_ids', 'vocab_size'
    """
    # TODO: look up the embedding row for each token id and build the cache
    return embedding_matrix[token_ids], {'token_ids': token_ids, 'vocab_size': embedding_matrix.shape[0]}

# Step 94 - token_embedding_backward
import numpy as np

def token_embedding_backward(d_out, cache):
    token_ids = cache['token_ids']
    vocab_size = cache['vocab_size']
    d_model = d_out.shape[-1]

    dE = np.zeros((vocab_size, d_model))

    np.add.at(dE, token_ids, d_out)

    return dE

# Step 95 - create_positional_embedding
def create_positional_embedding(block_size, d_model, scale=0.02):
    """Initialize the learned positional embedding matrix P of shape (block_size, d_model)."""
    # TODO: build a (block_size, d_model) matrix of small random values scaled by `scale`
    return scale_w_small(make_2d_random(block_size, d_model, None), scale)

# Step 96 - slice_positional_embedding
import numpy as np

def slice_positional_embedding(positional_matrix, seq_len):
    """Return the first seq_len rows of the positional embedding matrix."""
    # TODO: return the leading seq_len rows of positional_matrix as a (seq_len, d_model) array.
    return positional_matrix[:seq_len,:]

# Step 97 - add_token_and_positional_embeddings
def add_token_and_positional_embeddings(token_emb, pos_emb):
    """Sum token embeddings (B,T,d_model) and positional embeddings (T,d_model)."""
    # TODO: combine token and positional embeddings into a single (B,T,d_model) tensor
    return elementwise_add(token_emb, pos_emb)

# Step 98 - embedding_sum_backward
def embedding_sum_backward(d_out):
    """Backprop through H = token_emb + pos_emb (with broadcasting over batch)."""
    # TODO: route d_out to both branches, reducing over the batch axis for pos_emb.
    return {'d_token_emb': d_out, 'd_pos_emb': sum_axis0(d_out)}

# Step 99 - create_qkv_projections
def create_qkv_projections(d_model, d_head, scale=0.02):
    # TODO: return a dict with 'Wq','Wk','Wv', each of shape (d_model, d_head)
    return {'Wq': scale_w_small(make_2d_random(d_model, d_head, 0), scale), 
    'Wk': scale_w_small(make_2d_random(d_model, d_head, 1), scale), 
    'Wv': scale_w_small(make_2d_random(d_model, d_head, 2), scale)}

# Step 100 - compute_query
import numpy as np

def compute_query(x, w_q):
    """Project x (B, T, d_model) into queries Q (B, T, d_head) using w_q."""
    # TODO: project x into the query space using w_q
    return matmul(x, w_q)

# Step 101 - compute_key
def compute_key(x, w_k):
    """Project x through Wk to get keys K of shape (B, T, d_head)."""
    # TODO: project the (B, T, d_model) input through w_k to produce (B, T, d_head) keys.
    return matmul(x,w_k)

# Step 102 - compute_value
def compute_value(x, w_v):
    # TODO: project x of shape (B, T, d_model) by w_v of shape (d_model, d_head)
    return matmul(x,w_v)

# Step 103 - compute_attention_scores
import numpy as np

def compute_attention_scores(q, k):
    """Return raw attention scores Q @ K^T with shape (B, T, T)."""
    # TODO: compute raw attention scores Q @ K^T per batch element
    # b, t, d_head = q.shape
    return matmul(q, k.swapaxes(-2,-1))

# Step 104 - scale_attention_scores
import numpy as np

def scale_attention_scores(scores, d_head):
    """Rescale (B, T, T) attention scores by a function of d_head."""
    # TODO: rescale the scores so their variance does not grow with d_head.
    return scores / np.sqrt(d_head)

# Step 105 - build_causal_mask
import numpy as np

def build_causal_mask(seq_len):
    """Return a (seq_len, seq_len) boolean lower-triangular mask."""
    # TODO: build a (T, T) boolean mask where True marks allowed (query, key) pairs
    return np.tri(seq_len, dtype=np.bool)

# Step 106 - apply_causal_mask
import numpy as np

def apply_causal_mask(scaled_scores, causal_mask):
    """Replace future positions in scaled_scores with -inf using causal_mask."""
    # TODO: return a (B,T,T) array where positions with causal_mask False are -inf...
    return np.where(causal_mask, scaled_scores, -np.inf)

# Step 107 - softmax_attention_weights
import numpy as np

def softmax_attention_weights(masked_scores):
    """Row-wise stable softmax over the last axis of (B, T, T) scores."""
    # TODO: apply numerically stable softmax along the last axis of masked_scores
    e_x = np.exp(masked_scores - np.max(masked_scores, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

# Step 108 - attention_weighted_values
import numpy as np

def attention_weighted_values(attn, v):
    """Combine attention weights with values: out = attn @ V.

    attn: (B, T, T) softmaxed attention weights
    v:    (B, T, d_head) value vectors
    returns: (B, T, d_head)
    """
    # TODO: mix the value vectors using the attention weights
    return matmul(attn, v)

# Step 109 - apply_output_projection
import numpy as np

def apply_output_projection(attn_out, w_o):
    """Project attention output (B,T,d_head) through Wo (d_head,d_model)."""
    # TODO: return attn_out projected through w_o to shape (B, T, d_model)
    return matmul(attn_out, w_o)

# Step 110 - output_projection_backward
def output_projection_backward(d_proj, cache):
    """Backprop through proj = attn_out @ w_o. Return {'d_attn_out', 'dw_o'}."""
    # TODO: backprop through proj = attn_out @ w_o, return gradients for attn_out and w_o
    d_in = attn_out.shape[-1]
    d_out = d_proj.shape[-1]
    return {'d_attn_out': matmul(d_proj, transpose_matrix(cache['w_o'])), 'dw_o': (matmul(transpose_matrix(cache['attn_out'].reshape(-1, d_in)), d_proj.reshape(-1, d_out)))}

# Step 111 - attention_value_backward
import numpy as np

def attention_value_backward(d_attn_out, cache):
    """Backprop through out = attn @ V.

    d_attn_out: (B, T, d_head) upstream gradient w.r.t. attention output.
    cache: dict with 'attn' of shape (B, T, T) and 'v' of shape (B, T, d_head).
    Returns dict with 'd_attn' (B, T, T) and 'd_v' (B, T, d_head).
    """
    # TODO: backprop through out = attn @ V to obtain gradients for attn and V.
    return {'d_attn': d_attn_out @ cache['v'].mT, 'd_v': cache['attn'].mT @ d_attn_out}

# Step 112 - masked_softmax_backward
import numpy as np

def masked_softmax_backward(d_attn, cache):
    """Backprop through the masked row-wise softmax.

    d_attn: ndarray of shape (B, T, T) -- gradient w.r.t. attention weights.
    cache: dict with 'attn' (B,T,T) and 'causal_mask' (T,T) boolean.
    Returns d_masked_scores of shape (B, T, T).
    """
    # TODO: propagate the softmax Jacobian per row and zero out masked positions.
    attn = cache['attn']
    causal_mask= cache['causal_mask']

    dot = np.sum(attn * d_attn, axis=-1, keepdims=True)

    j = attn * (d_attn - dot)

    return np.where(causal_mask[None,:,:], j, 0)

# Step 113 - scale_scores_backward
import numpy as np

def scale_scores_backward(d_scaled_scores, d_head):
    """Backprop through the 1/sqrt(d_head) attention score scaling."""
    # TODO: propagate d_scaled_scores back through the sqrt(d_head) scaling
    return d_scaled_scores / np.sqrt(d_head)

# Step 114 - qk_scores_backward
import numpy as np

def qk_scores_backward(d_scores, cache):
    """Backprop through scores = Q @ K^T.

    d_scores: (B, T, T)
    cache: dict with 'q' and 'k', each (B, T, d_head)
    returns: {'d_q': (B, T, d_head), 'd_k': (B, T, d_head)}
    """
    # TODO: backprop scores = Q @ K^T to obtain gradients for Q and K
    return {'d_q': d_scores @ cache['k'], 'd_k': d_scores.mT @ cache['q']}

# Step 115 - qkv_projection_backward
def qkv_projection_backward(d_q, d_k, d_v, cache):
    # TODO: backprop through Q=x@Wq, K=x@Wk, V=x@Wv to get dx and dw_q, dw_k, dw_v.
    x = cache["x"]
    w_q = cache["w_q"]
    w_k = cache["w_k"]
    w_v = cache["w_v"]

    # Flatten batch and sequence dimensions
    x_flat = x.reshape(-1, x.shape[-1])
    dq_flat = d_q.reshape(-1, d_q.shape[-1])
    dk_flat = d_k.reshape(-1, d_k.shape[-1])
    dv_flat = d_v.reshape(-1, d_v.shape[-1])

    # Weight gradients
    dw_q = x_flat.T @ dq_flat
    dw_k = x_flat.T @ dk_flat
    dw_v = x_flat.T @ dv_flat

    # Input gradient
    dx = (
        d_q @ w_q.T
        + d_k @ w_k.T
        + d_v @ w_v.T
    )

    return {
        "dw_q": dw_q,
        "dw_k": dw_k,
        "dw_v": dw_v,
        "dx": dx
    }

# Step 116 - choose_attention_head_config
def choose_attention_head_config(d_model, n_heads):
    """Return a config dict {'n_heads', 'd_head', 'd_model'} for multi-head attention."""
    # TODO: split d_model into n_heads equal-sized d_head chunks and return the config dict
    if d_model % n_heads != 0:
        raise ValueError
    return {'n_heads': n_heads, 'd_head': d_model // n_heads, 'd_model': d_model
    }

# Step 117 - create_multihead_qkv_projections
def create_multihead_qkv_projections(d_model, scale=0.02):
    """Initialize Wq, Wk, Wv as (d_model, d_model) matrices for multi-head attention."""
    # TODO: build a dict with keys 'Wq', 'Wk', 'Wv', each a scaled (d_model, d_model) random matrix
    return {'Wq': scale_w_small(make_2d_random(d_model, d_model, 0), scale),
    'Wk': scale_w_small(make_2d_random(d_model, d_model, 1), scale),
    'Wv': scale_w_small(make_2d_random(d_model, d_model, 2), scale)
    }

# Step 118 - create_multihead_output_projection
def create_multihead_output_projection(d_model, scale=0.02):
    """Initialize Wo of shape (d_model, d_model) for multi-head attention output projection."""
    # TODO: build a (d_model, d_model) random matrix and scale it down by `scale`.
    return scale_w_small(make_2d_random(d_model, d_model, 0), scale)

# Step 119 - reshape_to_heads
import numpy as np

def reshape_to_heads(x, n_heads, d_head):
    """Reshape (B, T, d_model) into (B, T, n_heads, d_head)."""
    # TODO: split the last dimension of x into n_heads chunks of size d_head
    B, T, d_model = x.shape
    return x.reshape(B,T, n_heads, d_head)

# Step 120 - transpose_heads_to_front
import numpy as np

def transpose_heads_to_front(x_heads):
    """Transpose (B, T, n_heads, d_head) to (B, n_heads, T, d_head)."""
    # TODO: move the heads axis in front of the time axis
    return x_heads.swapaxes(1,2)

# Step 121 - get_multihead_n_heads
def get_multihead_n_heads(config):
    # TODO: return the number of attention heads stored in the multi-head config dict.
    return config['n_heads']

# Step 122 - get_multihead_sequence_length
import numpy as np

def get_multihead_sequence_length(x):
    """Return T from x of shape (B, T, d_model)."""
    # TODO: return the sequence length T from the (B, T, d_model) tensor.
    return x.shape[1]

# Step 123 - compute_d_head
def compute_d_head(d_model, n_heads):
    # TODO: return the per-head dimension d_head for multi-head attention.
    if d_model % n_heads != 0:
        raise ValueError
    return d_model // n_heads

# Step 124 - multihead_masked_softmax_scores
def multihead_masked_softmax_scores(scores, mask):
    """Apply causal mask and row-wise softmax to multi-head attention scores.

    Args:
        scores: ndarray of shape (B, n_heads, T, T)
        mask:   ndarray of shape (T, T), True where positions are kept

    Returns:
        weights: ndarray of shape (B, n_heads, T, T)
    """
    # TODO: mask future positions then row-wise softmax over the last axis
    scores_mask = apply_causal_mask(scores, mask)
    score_causal = stable_softmax_2d_rowwise(scores_mask)
    return score_causal

# Step 125 - multihead_weighted_sum
import numpy as np

def multihead_weighted_sum(weights, v_heads):
    """Compute per-head attention output as weights @ V across all heads."""
    # TODO: combine attention weights with values across heads
    return matmul(weights, v_heads)

# Step 126 - transpose_heads_to_back
def transpose_heads_to_back(x_heads):
    # TODO: move the heads axis back so the result has shape (B, T, n_heads, d_head).
    return x_heads.swapaxes(1,2)

# Step 127 - get_multihead_output_sequence_length
def get_multihead_output_sequence_length(x_heads_back):
    """Return T from a (B, T, n_heads, d_head) tensor."""
    # TODO: read the sequence-length dimension from x_heads_back's shape
    return x_heads_back.shape[1]

# Step 128 - merge_heads_to_d_model
import numpy as np

def merge_heads_to_d_model(x_heads_back):
    """Reshape (B, T, n_heads, d_head) into (B, T, d_model)."""
    # TODO: collapse the last two axes into a single d_model axis
    B, T, n, d = x_heads_back.shape
    return x_heads_back.reshape(B,T, n*d)

# Step 129 - multihead_output_projection_forward
def multihead_output_projection_forward(merged, w_out, b_out):
    """Project the merged multi-head output through the output linear layer.

    Inputs:
      merged: (B, T, d_model)
      w_out:  (d_model, d_model)
      b_out:  (d_model,)
    Returns dict with keys {'out', 'cache'}; cache holds {'merged', 'w_out'}.
    """
    # TODO: project merged through w_out, add b_out, and stash inputs in the cache.
    return {'out': merged @ w_out + b_out, 'cache': {'merged': merged, 'w_out': w_out}}

# Step 130 - multihead_reshape_transpose_backward
def multihead_reshape_transpose_backward(d_merged, shape_info):
    """Invert merge_heads_to_d_model to recover (B, n_heads, T, d_head) gradients."""
    # TODO: undo the merge/transpose/reshape chain from the forward pass
    return transpose_heads_to_front(reshape_to_heads(d_merged, shape_info['n_heads'], shape_info['d_head']))

# Step 131 - ffn_linear_one_forward
def ffn_linear_one_forward(x, w1, b1):
    """First FFN linear: lift (B, T, d_model) up to (B, T, d_ff) and add bias."""
    # TODO: apply the first FFN linear that expands d_model to d_ff
    return {'h1': bias_add_forward(linear_forward(x, w1)['y'], b1)['y'],
    'cache': {'x': x, 'w1': w1}
    }

# Step 132 - ffn_activation_forward
def ffn_activation_forward(h1):
    """Apply ReLU to FFN hidden pre-activations.

    Args:
        h1: ndarray of shape (B, T, d_ff)

    Returns:
        a1: ndarray of shape (B, T, d_ff)
        cache: dict with key 'h1'
    """
    # TODO: apply ReLU activation in the FFN hidden layer and cache h1
    return relu_forward(h1)['y'], {'h1': h1}

# Step 133 - ffn_linear_two_forward
def ffn_linear_two_forward(a1, w2, b2):
    # TODO: project a1 (B, T, d_ff) down to (B, T, d_model) using w2 and b2, return h2 and cache
    return {'h2': a1@w2+b2, 'cache': {'a1': a1, 'w2': w2}}

# Step 134 - ffn_backward
def ffn_backward(d_out, cache):
    """Backprop through linear2 -> ReLU -> linear1 of the FFN.

    cache keys: 'x', 'w1', 'h1', 'a1', 'w2'.
    Returns dict with keys: 'dx', 'dw1', 'db1', 'dw2', 'db2'.
    """
    # TODO: route d_out back through linear2, ReLU, and linear1 to get input and param grads
    x = cache['x']
    w1 = cache['w1']
    h1 = cache['h1']
    a1 = cache['a1']
    w2 = cache['w2']

    # Flatten (B, T, D) -> (B*T, D)
    x_flat = x.reshape(-1, x.shape[-1])
    h1_flat = h1.reshape(-1, h1.shape[-1])
    a1_flat = a1.reshape(-1, a1.shape[-1])
    dout_flat = d_out.reshape(-1, d_out.shape[-1])

    # Linear 2 backward
    linear2_cache = {'x': a1_flat, 'w': w2}

    da1_flat = linear_backward_dx(dout_flat, linear2_cache)
    dw2 = linear_backward_dw(dout_flat, linear2_cache)
    db2 = bias_add_backward_db(dout_flat, {})

    # ReLU backward
    relu_cache = {'x': h1_flat}
    dh1_flat = relu_backward(da1_flat, relu_cache)

    # Linear 1 backward
    linear1_cache = {'x': x_flat, 'w': w1}

    dx_flat = linear_backward_dx(dh1_flat, linear1_cache)
    dw1 = linear_backward_dw(dh1_flat, linear1_cache)
    db1 = bias_add_backward_db(dh1_flat, {})

    # Restore original input shape
    dx = dx_flat.reshape(x.shape)

    return {
        'dx': dx,
        'dw1': dw1,
        'db1': db1,
        'dw2': dw2,
        'db2': db2
    }

# Step 135 - residual_forward
def residual_forward(x, sublayer_out):
    """Return x + sublayer_out for a residual connection."""
    # TODO: add the sublayer output to its input to form a residual connection.
    return x + sublayer_out

# Step 136 - residual_backward
def residual_backward(d_y):
    """Backprop through y = x + sublayer_out. Returns (d_x, d_sublayer_out)."""
    # TODO: route the upstream gradient to both branches of the residual add.
    d_x = d_y.copy()
    d_out = d_y.copy()
    return d_x, d_out

# Step 137 - pre_layernorm_sublayer_forward
def pre_layernorm_sublayer_forward(x, ln_params, sublayer_fn, sublayer_params):
    # TODO: apply LayerNorm to x, run sublayer_fn on the result, then residual-add back to x.
    # 1. LayerNorm
    ln_result = layernorm_forward_affine(
        x,
        **ln_params,
        eps=1e-5
    )

    x_norm = ln_result['y']
    ln_cache = ln_result['cache']

    # 2. Sublayer
    sublayer_result = sublayer_fn(x_norm, sublayer_params)

    sublayer_out = sublayer_result['y']
    sublayer_cache = sublayer_result['cache']

    # 3. Residual connection (use original x)
    y = residual_forward(x, sublayer_out)

    # 4. Return output and caches
    return {
        'y': y,
        'cache': {
            'x': x,
            'ln_cache': ln_cache,
            'sublayer_cache': sublayer_cache
        }
    }

# Step 138 - transformer_block_forward
def transformer_block_forward(x, block_params):
    """Run one pre-LN Transformer block forward.

    Args:
        x: ndarray of shape (B, T, d_model).
        block_params: dict with keys 'ln1', 'attn', 'ln2', 'ffn'.

    Returns:
        dict with 'y' (B, T, d_model) and 'cache' with keys
        'attn_branch' and 'ffn_branch'.
    """
    # TODO: compose pre-LN attention sublayer then pre-LN FFN sublayer with residuals
    B, T, d_model = x.shape

    # ========== Attention branch: Pre-LN ==========

    ln1 = layernorm_forward_affine(
        x,
        **block_params['ln1'],
            )

    x_norm = ln1['y']
    attn_params = block_params['attn']

    # Q, K, V projections
    Q = x_norm @ attn_params['Wq']
    K = x_norm @ attn_params['Wk']
    V = x_norm @ attn_params['Wv']

    # Split into heads
    num_heads = attn_params.get('num_heads', 2)
    d_head = d_model // num_heads

    Q = Q.reshape(B, T, num_heads, d_head).transpose(0, 2, 1, 3)
    K = K.reshape(B, T, num_heads, d_head).transpose(0, 2, 1, 3)
    V = V.reshape(B, T, num_heads, d_head).transpose(0, 2, 1, 3)

    # Scaled dot-product causal attention
    scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(d_head)

    causal_mask = np.tril(np.ones((T, T), dtype=bool))
    scores = np.where(causal_mask[None, None, :, :], scores, -1e9)

    scores = scores - np.max(scores, axis=-1, keepdims=True)
    attn_weights = np.exp(scores)
    attn_weights /= np.sum(attn_weights, axis=-1, keepdims=True)

    head_outputs = attn_weights @ V

    # Merge heads
    merged = head_outputs.transpose(0, 2, 1, 3).reshape(B, T, d_model)

    # Output projection
    attn_out = multihead_output_projection_forward(
        merged,
        attn_params['Wo'],
        attn_params['bo']
    )

    x1 = residual_forward(x, attn_out['out'])

    attn_cache = {
        'x': x,
        'ln_cache': ln1['cache'],
        'Q': Q,
        'K': K,
        'V': V,
        'attn_weights': attn_weights,
        'merged': merged,
        'output_projection_cache': attn_out['cache']
    }

    # ========== FFN branch: Pre-LN ==========

    ln2 = layernorm_forward_affine(
        x1,
        **block_params['ln2'],
            )

    ffn_params = block_params['ffn']

    linear1 = ffn_linear_one_forward(
        ln2['y'],
        ffn_params['w1'],
        ffn_params['b1']
    )

    a1, activation_cache = ffn_activation_forward(linear1['h1'])

    linear2 = ffn_linear_two_forward(
        a1,
        ffn_params['w2'],
        ffn_params['b2']
    )

    y = residual_forward(x1, linear2['h2'])

    ffn_cache = {
        'x': x1,
        'ln_cache': ln2['cache'],
        'linear1_cache': linear1['cache'],
        'activation_cache': activation_cache,
        'linear2_cache': linear2['cache']
    }

    return {
        'y': y,
        'cache': {
            'attn_branch': attn_cache,
            'ffn_branch': ffn_cache
        }
    }

# Step 139 - transformer_block_backward
def transformer_block_backward(d_y, cache, block_params):
    """Backward pass for a pre-LN Transformer block.

    Args:
        d_y: upstream gradient w.r.t. block output, shape (B, T, D).
        cache: dict from transformer_block_forward, with keys 'attn_branch' and 'ffn_branch'.
        block_params: nested dict with keys 'ln1', 'attn', 'ln2', 'ffn'.

    Returns:
        (d_x, grads) where d_x has shape (B, T, D) and grads is a nested dict
        with keys 'ln1', 'ln2', 'attn', 'ffn' mirroring block_params.
    """
    # Tip: recover x from cache['attn_branch']['x'] and call _complete_block_cache(x, block_params)
    # to guarantee every field the backward helpers need is present, no matter what the forward saved.
    # TODO: reverse the FFN branch then the attention branch, summing residual + sublayer gradients
    # Recover complete cache
    x = cache['attn_branch']['x']
    complete_cache = _complete_block_cache(x, block_params)

    attn_branch = complete_cache['attn_branch']
    ffn_branch = complete_cache['ffn_branch']

    # =====================================
    # 1. Backward through FFN branch
    # y = h1 + FFN(LN2(h1))
    # =====================================

    # Backward through FFN sublayer
    d_ffn_z, ffn_grads = _ffn_sublayer_backward(
        d_y,
        ffn_branch['sublayer_cache'],
        block_params['ffn']
    )

    # Backward through LN2


    ln2_grads = layernorm_backward_full(d_ffn_z, ffn_branch['ln_cache'])
    d_ffn_ln = ln2_grads['dx']
    d_gamma2 = ln2_grads['dgamma']
    d_beta2 = ln2_grads['dbeta']

    # Residual skip + sublayer gradient
    d_h1 = d_y + d_ffn_ln

    # =====================================
    # 2. Backward through Attention branch
    # h1 = x + Attn(LN1(x))
    # =====================================

    # Backward through attention sublayer
    d_attn_z, attn_grads = _attn_sublayer_backward(
        d_h1,
        attn_branch['sublayer_cache'],
        block_params['attn']
    )

    # Backward through LN1
    ln1_grads = layernorm_backward_full(d_attn_z, attn_branch['ln_cache'])
    d_attn_ln = ln1_grads['dx']
    d_gamma1 = ln1_grads['dgamma']
    d_beta1 = ln1_grads['dbeta']

    # Residual skip + sublayer gradient
    d_x = d_h1 + d_attn_ln

    # =====================================
    # 3. Assemble parameter gradients
    # =====================================

    grads = {
        'ln1': {
            'gamma': d_gamma1,
            'beta': d_beta1
        },
        'ln2': {
            'gamma': d_gamma2,
            'beta': d_beta2
        },
        'attn': attn_grads,
        'ffn': ffn_grads
    }

    return d_x, grads

# Step 140 - stack_transformer_blocks
import numpy as np

def stack_transformer_blocks(n_layers, d_model, n_heads, d_ff):
    """Build a list of n_layers Transformer block parameter dicts.

    Each block dict has keys 'ln1', 'attn', 'ln2', 'ffn'.
    """
    # TODO: create n_layers initialized block parameter dicts and return them as a list
    blocks = []

    for _ in range(n_layers):
        # LayerNorm parameters
        ln1 = {
            'gamma': np.ones(d_model),
            'beta': np.zeros(d_model)
        }

        ln2 = {
            'gamma': np.ones(d_model),
            'beta': np.zeros(d_model)
        }

        # Attention parameters
        qkv = create_multihead_qkv_projections(d_model)
        Wo = create_multihead_output_projection(d_model)

        attn = {
            'Wq': qkv['Wq'],
            'Wk': qkv['Wk'],
            'Wv': qkv['Wv'],
            'Wo': Wo,
            'bo': np.zeros(d_model),
        }

        # FFN parameters
        ffn = {
            'W1': scale_w_small(
                make_2d_random(d_model, d_ff, 3), 0.02
            ),
            'b1': np.zeros(d_ff),
            'W2': scale_w_small(
                make_2d_random(d_ff, d_model, 4), 0.02
            ),
            'b2': np.zeros(d_model)
        }

        blocks.append({
            'ln1': ln1,
            'attn': attn,
            'ln2': ln2,
            'ffn': ffn
        })

    return blocks

# Step 141 - forward_through_all_blocks
def forward_through_all_blocks(x, blocks):
    """Run x through every Transformer block in order, collecting caches."""
    # TODO: thread x through each block in `blocks`, collecting per-block caches
    caches = []

    for block_params in blocks:
        out = transformer_block_forward(x, block_params)

        x = out['y']
        caches.append(out['cache'])

    return x, caches

# Step 142 - backward_through_all_blocks
def backward_through_all_blocks(d_y, caches, blocks):
    """Backprop through a stack of Transformer blocks.

    Inputs:
      d_y     : (B, T, d_model) upstream gradient at the top of the stack
      caches  : list of per-block forward caches
      blocks  : list of per-block parameter dicts

    Returns:
      d_x        : (B, T, d_model) gradient at the input of the stack
      grads_list : list of per-block parameter-gradient dicts, in block order
    """
    # TODO: walk the blocks in reverse, calling transformer_block_backward each step.
    grads_list = [None] * len(blocks)

    # Backward từ block cuối về block đầu
    for i in range(len(blocks) - 1, -1, -1):
        d_y, grads_block = transformer_block_backward(
            d_y,
            caches[i],
            blocks[i]
        )

        grads_list[i] = grads_block

    return d_y, grads_list

# Step 143 - final_layernorm_forward
def final_layernorm_forward(x, gamma, beta):
    """Apply LayerNorm to a (B, T, d_model) tensor with affine params gamma, beta.

    Returns (y, cache) where cache has keys 'x', 'mean', 'var', 'x_hat', 'gamma'.
    """
    # TODO: normalize each (b, t) position across the d_model channels, then apply gamma/beta.
    result = layernorm_forward_affine(
        x,
        gamma,
        beta,
        eps=1e-5
    )

    return result['y'], result['cache']

# Step 144 - lm_head_linear_forward
def lm_head_linear_forward(x, w_lm, b_lm):
    """Project hidden states (B,T,d_model) to logits (B,T,vocab_size)."""
    # TODO: project final hidden states to vocab-size logits via the language model head.
    logits = x @ w_lm + b_lm

    return {
        'logits': logits,
        'cache': {
            'x': x,
            'w_lm': w_lm
        }
    }

# Step 145 - full_model_forward
def full_model_forward(x_ids, model_params):
    """Run embeddings, all blocks, final LN, and LM head; return logits and caches."""
    # TODO: chain token+positional embeddings, Transformer blocks, final LayerNorm, and LM head.
    # 1. Token embeddings
    token_emb, emb_cache = token_embedding_forward(
        x_ids,
        model_params['tok_emb']
    )

    # 2. Positional embeddings
    seq_len = x_ids.shape[1]
    pos_emb = slice_positional_embedding(
        model_params['pos_emb'],
        seq_len
    )

    # 3. Combine token + positional embeddings
    x = add_token_and_positional_embeddings(token_emb, pos_emb)

    # 4. Transformer blocks
    x, block_caches = forward_through_all_blocks(
        x,
        model_params['blocks']
    )

    # 5. Final LayerNorm
    x, ln_f_cache = final_layernorm_forward(
        x,
        model_params['ln_f']['gamma'],
        model_params['ln_f']['beta']
    )

    # 6. LM head
    lm_out = lm_head_linear_forward(
        x,
        model_params['lm_head']['w_lm'],
        model_params['lm_head']['b_lm']
    )

    caches = {
    'emb': {
        'tok_cache': emb_cache,
        'seq_len': seq_len
    },
    'blocks': block_caches,
    'ln_f': ln_f_cache,
    'lm_head': lm_out['cache']
}

    return lm_out['logits'], caches

# Step 146 - full_model_backward
def full_model_backward(d_logits, caches, model_params):
    """Propagate d_logits back through LM head, final LN, blocks, and embeddings.

    Args:
        d_logits: (B, T, V) gradient w.r.t. the model output
        caches: nested dict from full_model_forward with keys
                'emb', 'blocks', 'ln_f', 'lm_head'
        model_params: nested dict matching the forward's parameter tree

    Returns:
        grads: nested dict mirroring model_params with keys
               'tok_emb', 'pos_emb', 'blocks', 'ln_f': {'gamma', 'beta'},
               'lm_head': {'w_lm', 'b_lm'}
    """
    # TODO: walk the forward chain in reverse, returning a grads tree shaped like model_params
    # =====================================
    # 1. Backward through LM Head
    # logits = x @ w_lm + b_lm
    # =====================================
    lm_cache = caches['lm_head']
    x_lm = lm_cache['x']
    w_lm = lm_cache['w_lm']

    d_x_lm = d_logits @ w_lm.T

    d_w_lm = (
        x_lm.reshape(-1, x_lm.shape[-1]).T
        @ d_logits.reshape(-1, d_logits.shape[-1])
    )

    d_b_lm = d_logits.sum(axis=(0, 1))

    # =====================================
    # 2. Backward through Final LayerNorm
    # =====================================
    ln_f_grads = layernorm_backward_full(d_x_lm, caches['ln_f'])

    d_x_ln = ln_f_grads['dx']
    d_gamma_f = ln_f_grads['dgamma']
    d_beta_f = ln_f_grads['dbeta']

    # =====================================
    # 3. Backward through Transformer blocks
    # =====================================
    d_x_blocks, block_grads = backward_through_all_blocks(
        d_x_ln,
        caches['blocks'],
        model_params['blocks']
    )

    # =====================================
    # 4. Backward through embedding sum
    # =====================================
    d_emb = d_x_blocks

    tok_cache = caches['emb']['tok_cache']
    token_ids = tok_cache['token_ids']

    # Token embedding gradient: scatter-add
    d_tok_emb = np.zeros_like(model_params['tok_emb'])
    np.add.at(d_tok_emb, token_ids, d_emb)

    # Positional embedding gradient: sum over batch
    seq_len = caches['emb']['seq_len']

    d_pos_emb = np.zeros_like(model_params['pos_emb'])
    d_pos_emb[:seq_len] = d_emb.sum(axis=0)

    # =====================================
    # 5. Assemble gradient tree
    # =====================================
    grads = {
        'tok_emb': d_tok_emb,
        'pos_emb': d_pos_emb,
        'blocks': block_grads,
        'ln_f': {
            'gamma': d_gamma_f,
            'beta': d_beta_f
        },
        'lm_head': {
            'w_lm': d_w_lm,
            'b_lm': d_b_lm
        }
    }

    return grads

# Step 147 - initialize_adam_moments
import numpy as np

def initialize_adam_moments(model_params):
    """Allocate zeroed Adam first- and second-moment buffers matching model_params."""
    # TODO: walk the nested parameter dict and build parallel (m, v) zero buffers
    if isinstance(model_params, dict):
        m = {}
        v = {}

        for key, value in model_params.items():
            m[key], v[key] = initialize_adam_moments(value)

        return m, v

    elif isinstance(model_params, list):
        m = []
        v = []

        for value in model_params:
            m_item, v_item = initialize_adam_moments(value)
            m.append(m_item)
            v.append(v_item)

        return m, v

    elif isinstance(model_params, np.ndarray):
        return np.zeros_like(model_params), np.zeros_like(model_params)

    else:
        return model_params, model_params

# Step 148 - initialize_adam_step_counter
def initialize_adam_step_counter():
    """Return the initial Adam step counter t."""
    # TODO: return the starting value of the Adam time-step counter.
    return 0

# Step 149 - adam_increment_step
def adam_increment_step(t):
    """Return t + 1 so Adam bias correction sees a positive step."""
    # TODO: return the next Adam step counter value
    return t + 1

# Step 150 - adam_update_first_moment
import numpy as np

def adam_update_first_moment(m, grad, beta1):
    """Return the updated Adam first-moment estimate."""
    # TODO: blend previous moment m with current grad using decay beta1
    return beta1 * m + (1 - beta1) * grad

# Step 151 - adam_update_second_moment
def adam_update_second_moment(v_prev, grad, beta2):
    """Update Adam's second-moment estimate v using squared gradient EMA."""
    # TODO: blend v_prev with the squared gradient using beta2
    return beta2 * v_prev + (1 - beta2) * (grad ** 2)

# Step 152 - adam_bias_correction
def adam_bias_correction(m, v, beta1, beta2, t):
    """Return bias-corrected (m_hat, v_hat) for Adam at step t."""
    # TODO: divide m and v by (1 - beta**t) factors to remove init bias
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    return m_hat, v_hat

# Step 153 - adam_parameter_update
import numpy as np

def adam_parameter_update(param, m_hat, v_hat, lr, eps):
    """Apply the Adam update: param - lr * m_hat / (sqrt(v_hat) + eps)."""
    # TODO: return the updated parameter array of the same shape as param.
    return param - lr * m_hat / (np.sqrt(v_hat) + eps)

# Step 154 - wire_full_training_loop
def wire_full_training_loop(params, train_ids, val_ids, block_size, batch_size, n_steps, lr, betas, eps):
    """Run the full GPT training loop for n_steps and return (updated_params, history)."""
    # TODO: drive sample-batch -> forward -> loss -> backward -> Adam-update for n_steps...
    beta1, beta2 = betas

    # Initialize Adam states
    m, v = initialize_adam_moments(params)

    rng = np.random.default_rng()
    history = []

    def update_tree(param_tree, grad_tree, m_tree, v_tree, t):
        """Recursively apply Adam updates to nested dict/list parameter trees."""

        if isinstance(param_tree, dict):
            for key in param_tree:
                param_tree[key] = update_tree(
                    param_tree[key],
                    grad_tree[key],
                    m_tree[key],
                    v_tree[key],
                    t
                )
            return param_tree

        elif isinstance(param_tree, list):
            for i in range(len(param_tree)):
                param_tree[i] = update_tree(
                    param_tree[i],
                    grad_tree[i],
                    m_tree[i],
                    v_tree[i],
                    t
                )
            return param_tree

        elif isinstance(param_tree, np.ndarray):
            # Update first and second moments
            m_new = adam_update_first_moment(
                m_tree, grad_tree, beta1
            )
            v_new = adam_update_second_moment(
                v_tree, grad_tree, beta2
            )

            # Bias correction
            m_hat, v_hat = adam_bias_correction(
                m_new, v_new, beta1, beta2, t
            )

            # Parameter update
            param_new = adam_parameter_update(
                param_tree, m_hat, v_hat, lr, eps
            )

            # Store updated moments
            m_tree[...] = m_new
            v_tree[...] = v_new

            return param_new

        else:
            return param_tree

    for step in range(n_steps):

        # 1. Sample mini-batch
        X, Y = get_batch(
            train_ids, block_size, batch_size, rng
        )

        # 2. Forward pass
        logits, caches = full_model_forward(X, params)

        # 3. Cross-entropy loss and gradient w.r.t. logits
        B, T, V = logits.shape

        # Numerically stable softmax
        shifted_logits = logits - np.max(
            logits, axis=-1, keepdims=True
        )
        exp_logits = np.exp(shifted_logits)
        probs = exp_logits / np.sum(
            exp_logits, axis=-1, keepdims=True
        )

        # Cross-entropy
        log_probs = shifted_logits - np.log(
            np.sum(exp_logits, axis=-1, keepdims=True)
        )
        loss = -np.mean(
            log_probs[np.arange(B)[:, None],
                      np.arange(T)[None, :], Y]
        )

        # Gradient of cross-entropy w.r.t. logits
        d_logits = probs.copy()
        batch_indices = np.arange(B)[:, None]
        time_indices = np.arange(T)[None, :]
        d_logits[batch_indices, time_indices, Y] -= 1
        d_logits /= (B * T)

        # 4. Backward pass
        grads = full_model_backward(
            d_logits, caches, params
        )

        # def check_finite(tree, path="root"):
        #     if isinstance(tree, dict):
        #         for k, v in tree.items():
        #             check_finite(v, f"{path}.{k}")

        #     elif isinstance(tree, list):
        #         for i, v in enumerate(tree):
        #             check_finite(v, f"{path}[{i}]")

        #     elif isinstance(tree, np.ndarray):
        #         if not np.all(np.isfinite(tree)):
        #             print("Non-finite gradient:", path)
        #             print("NaN:", np.isnan(tree).sum())
        #             print("Inf:", np.isinf(tree).sum())
        # check_finite(grads)
        # 5. Adam update
        params = update_tree(
            params, grads, m, v, step + 1
        )
        # check_finite(params, "params")

        # 6. Record training loss
        history.append({
            'step': step,
            'train_loss': float(loss)
        })

    return params, history

# Step 155 - logging_and_validation_loss
def logging_and_validation_loss(params, val_ids, block_size, batch_size, n_eval_batches):
    """Estimate validation cross-entropy loss by averaging over several batches."""
    # TODO: sample n_eval_batches from val_ids and average the per-batch cross-entropy loss
    rng = np.random.default_rng(42)
    losses = []

    for _ in range(n_eval_batches):
        # 1. Sample validation batch
        X, Y = get_batch(
            val_ids, block_size, batch_size, rng
        )

        # 2. Forward pass
        logits, _ = full_model_forward(X, params)

        B, T, V = logits.shape

        # 3. Stable softmax / log-softmax
        shifted_logits = logits - np.max(
            logits, axis=-1, keepdims=True
        )

        exp_logits = np.exp(shifted_logits)
        sum_exp = np.sum(exp_logits, axis=-1, keepdims=True)

        log_probs = shifted_logits - np.log(sum_exp)

        # 4. Cross-entropy against target IDs
        batch_indices = np.arange(B)[:, None]
        time_indices = np.arange(T)[None, :]

        loss = -np.mean(
            log_probs[batch_indices, time_indices, Y]
        )

        losses.append(loss)

    # 5. Average across evaluation batches
    return float(np.mean(losses))

# Step 156 - encode_prompt
import numpy as np

def encode_prompt(prompt, stoi):
    """Encode a string prompt to an int ndarray of shape (1, T)."""
    # TODO: convert prompt characters to ids via stoi and reshape to (1, T)
    token_ids = encode_string(prompt, stoi)

    return np.array(token_ids, dtype=np.int64).reshape(1, -1)

# Step 157 - crop_context_to_block_size
def crop_context_to_block_size(context_ids, block_size):
    # TODO: keep only the most recent block_size tokens of a (1, T) context
    return context_ids[:, -block_size:]

# Step 158 - forward_to_get_logits
def forward_to_get_logits(params, context_ids):
    """Run the full model forward and return only the logits tensor."""
    # TODO: drive the full Tiny GPT forward pipeline and return logits of shape (1, T, V).
    logits, _ = full_model_forward(context_ids, params)

    return logits

# Step 159 - take_last_position_logits
def take_last_position_logits(logits):
    """Return logits at the final time step with shape (1, vocab_size)."""
    # TODO: slice out the logits at the final time step from a (1, T, V) tensor.
    return logits[:, -1, :]

# Step 160 - apply_temperature
def apply_temperature(logits, temperature):
    """Scale logits by 1/temperature before softmax sampling."""
    # TODO: rescale logits by the temperature to sharpen or flatten sampling
    return logits / temperature

# Step 161 - top_k_filter
def top_k_filter(logits, k):
    """Return logits with all but the top-k entries per row set to -inf."""
    # TODO: keep only the top-k logits per row, replace the rest with -inf.
    vocab_size = logits.shape[-1]

    if k >= vocab_size:
        return logits.copy()

    if k <= 0:
        raise ValueError("k must be positive")

    # Get indices of exactly the top-k logits in each row
    top_k_indices = np.argpartition(logits, -k, axis=-1)[:, -k:]

    # Build mask
    mask = np.zeros_like(logits, dtype=bool)
    np.put_along_axis(mask, top_k_indices, True, axis=-1)

    return np.where(mask, logits, -np.inf)

# Step 162 - softmax_to_probs
def softmax_to_probs(logits):
    """Convert (1, V) logits into a row-wise probability distribution."""
    # TODO: apply numerically stable row-wise softmax to the input logits
    return stable_softmax_2d_rowwise(logits)

# Step 163 - sample_one_token
def sample_one_token(probs, rng):
    """Sample one token id from probs of shape (1, vocab_size) using rng."""
    # TODO: draw a single next-token id from the categorical distribution probs[0]
    return int(rng.choice(probs.shape[-1], p=probs[0]))

# Step 164 - append_token_to_sequence
import numpy as np

def append_token_to_sequence(context_ids, token_id):
    """Append token_id as a new final column to context_ids of shape (1, T)."""
    # TODO: return a (1, T+1) int array with token_id appended on the time axis
    return np.concatenate([context_ids, np.array([[token_id]], dtype=context_ids.dtype)], axis=1)

# Step 165 - generation_loop_for_n_steps
def generation_loop_for_n_steps(params, prompt_ids, n_new_tokens, block_size, temperature, top_k, rng):
    """Iteratively generate n_new_tokens by repeatedly forwarding the cropped context."""
    # TODO: loop n_new_tokens times: crop, forward, last-step, temperature, top-k, softmax, sample, append
    context_ids = prompt_ids.copy()

    for _ in range(n_new_tokens):
        # 1. Crop context to the model's positional embedding limit
        cropped_context = crop_context_to_block_size(
            context_ids, block_size
        )

        # 2. Forward pass
        logits = forward_to_get_logits(
            params, cropped_context
        )

        # 3. Extract logits at the last position
        logits = take_last_position_logits(logits)

        # 4. Apply temperature
        logits = apply_temperature(logits, temperature)

        # 5. Apply top-k filtering
        logits = top_k_filter(logits, top_k)

        # 6. Convert logits to probabilities
        probs = softmax_to_probs(logits)

        # 7. Sample next token
        token_id = sample_one_token(probs, rng)

        # 8. Append sampled token to running context
        context_ids = append_token_to_sequence(
            context_ids, token_id
        )

    return context_ids

# Step 166 - decode_final_sequence
def decode_final_sequence(generated_ids, itos):
    """Decode a (1, T) id tensor into a string using itos."""
    # TODO: take the single row of generated_ids and decode it into a string.
    return decode_ids(generated_ids[0].tolist(), itos)

