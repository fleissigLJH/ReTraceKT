"""
Parallel scan operation (Blelloch version) implemented in PyTorch.

This is the efficient O(log T) parallel prefix-scan used by the Mamba block
(blocks.py) to evaluate the selective state-space recurrence

    H[t] = A[t] * H[t-1] + X[t],   H[0] = 0

in parallel instead of sequentially, both in the forward and backward passes.
"""

import math

import torch
import torch.nn.functional as F


def npo2(len):
    """Return the next power of 2 greater than or equal to `len`."""
    return 2 ** math.ceil(math.log2(len))


def pad_npo2(X):
    """
    Pad the length dimension of the input to the next power of 2.

    Args:
        X : (B, L, D, N)

    Returns:
        Y : (B, npo2(L), D, N)
    """
    len_npo2 = npo2(X.size(1))
    pad_tuple = (0, 0, 0, 0, 0, len_npo2 - X.size(1))
    return F.pad(X, pad_tuple, "constant", 0)


class PScan(torch.autograd.Function):
    @staticmethod
    def pscan(A, X):
        # A : (B, D, L, N)
        # X : (B, D, L, N)
        #
        # Modifies X in place with a parallel scan, i.e. X is populated with
        #     H[t] = A[t] * H[t-1] + X[t],  H[0] = 0
        # computed in parallel (2*log2(T) sequential steps instead of T).
        #
        # Only supports sequence lengths L that are powers of two.

        B, D, L, _ = A.size()
        num_steps = int(math.log2(L))

        # Up sweep (last 2 steps unfolded).
        Aa = A
        Xa = X
        for _ in range(num_steps - 2):
            T = Xa.size(2)
            Aa = Aa.view(B, D, T // 2, 2, -1)
            Xa = Xa.view(B, D, T // 2, 2, -1)

            Xa[:, :, :, 1].add_(Aa[:, :, :, 1].mul(Xa[:, :, :, 0]))
            Aa[:, :, :, 1].mul_(Aa[:, :, :, 0])

            Aa = Aa[:, :, :, 1]
            Xa = Xa[:, :, :, 1]

        # Only 4, 2 or 1 nodes remain.
        if Xa.size(2) == 4:
            Xa[:, :, 1].add_(Aa[:, :, 1].mul(Xa[:, :, 0]))
            Aa[:, :, 1].mul_(Aa[:, :, 0])

            Xa[:, :, 3].add_(Aa[:, :, 3].mul(Xa[:, :, 2] + Aa[:, :, 2].mul(Xa[:, :, 1])))
        elif Xa.size(2) == 2:
            Xa[:, :, 1].add_(Aa[:, :, 1].mul(Xa[:, :, 0]))
            return
        else:
            return

        # Down sweep (first 2 steps unfolded).
        Aa = A[:, :, 2**(num_steps - 2) - 1:L:2**(num_steps - 2)]
        Xa = X[:, :, 2**(num_steps - 2) - 1:L:2**(num_steps - 2)]
        Xa[:, :, 2].add_(Aa[:, :, 2].mul(Xa[:, :, 1]))
        Aa[:, :, 2].mul_(Aa[:, :, 1])

        for k in range(num_steps - 3, -1, -1):
            Aa = A[:, :, 2**k - 1:L:2**k]
            Xa = X[:, :, 2**k - 1:L:2**k]

            T = Xa.size(2)
            Aa = Aa.view(B, D, T // 2, 2, -1)
            Xa = Xa.view(B, D, T // 2, 2, -1)

            Xa[:, :, 1:, 0].add_(Aa[:, :, 1:, 0].mul(Xa[:, :, :-1, 1]))
            Aa[:, :, 1:, 0].mul_(Aa[:, :, :-1, 1])

    @staticmethod
    def pscan_rev(A, X):
        # A : (B, D, L, N)
        # X : (B, D, L, N)
        #
        # The same scan as above, but in reverse. Used in the backward pass.
        # Only supports sequence lengths L that are powers of two.

        B, D, L, _ = A.size()
        num_steps = int(math.log2(L))

        # Up sweep (last 2 steps unfolded).
        Aa = A
        Xa = X
        for _ in range(num_steps - 2):
            T = Xa.size(2)
            Aa = Aa.view(B, D, T // 2, 2, -1)
            Xa = Xa.view(B, D, T // 2, 2, -1)

            Xa[:, :, :, 0].add_(Aa[:, :, :, 0].mul(Xa[:, :, :, 1]))
            Aa[:, :, :, 0].mul_(Aa[:, :, :, 1])

            Aa = Aa[:, :, :, 0]
            Xa = Xa[:, :, :, 0]

        # Only 4, 2 or 1 nodes remain.
        if Xa.size(2) == 4:
            Xa[:, :, 2].add_(Aa[:, :, 2].mul(Xa[:, :, 3]))
            Aa[:, :, 2].mul_(Aa[:, :, 3])

            Xa[:, :, 0].add_(Aa[:, :, 0].mul(Xa[:, :, 1].add(Aa[:, :, 1].mul(Xa[:, :, 2]))))
        elif Xa.size(2) == 2:
            Xa[:, :, 0].add_(Aa[:, :, 0].mul(Xa[:, :, 1]))
            return
        else:
            return

        # Down sweep (first 2 steps unfolded).
        Aa = A[:, :, 0:L:2**(num_steps - 2)]
        Xa = X[:, :, 0:L:2**(num_steps - 2)]
        Xa[:, :, 1].add_(Aa[:, :, 1].mul(Xa[:, :, 2]))
        Aa[:, :, 1].mul_(Aa[:, :, 1])

        for k in range(num_steps - 3, -1, -1):
            Aa = A[:, :, 0:L:2**k]
            Xa = X[:, :, 0:L:2**k]

            T = Xa.size(2)
            Aa = Aa.view(B, D, T // 2, 2, -1)
            Xa = Xa.view(B, D, T // 2, 2, -1)

            Xa[:, :, :-1, 1].add_(Aa[:, :, :-1, 1].mul(Xa[:, :, 1:, 0]))
            Aa[:, :, :-1, 1].mul_(Aa[:, :, 1:, 0])

    @staticmethod
    def forward(ctx, A_in, X_in):
        """
        Apply the parallel scan and return a new tensor.
        Prefer sequence lengths that are powers of two for best efficiency.

        Args:
            A_in : (B, L, D, N)
            X_in : (B, L, D, N)

        Returns:
            H : (B, L, D, N)
        """
        L = X_in.size(1)

        # Cloning is required because of the in-place operations.
        if L == npo2(L):
            A = A_in.clone()
            X = X_in.clone()
        else:
            # Pad (and clone) the tensors to the next power of two.
            A = pad_npo2(A_in)  # (B, npo2(L), D, N)
            X = pad_npo2(X_in)  # (B, npo2(L), D, N)

        # Prepare the tensors.
        A = A.transpose(2, 1)  # (B, D, npo2(L), N)
        X = X.transpose(2, 1)  # (B, D, npo2(L), N)

        # Parallel scan (modifies X in place).
        PScan.pscan(A, X)

        ctx.save_for_backward(A_in, X)

        # Slice [:, :L] (drop the padding if any).
        return X.transpose(2, 1)[:, :L]

    @staticmethod
    def backward(ctx, grad_output_in):
        """
        Propagate the gradient from the output back to the inputs.

        Args:
            ctx            : saved A_in : (B, L, D, N), X : (B, D, L, N)
            grad_output_in : (B, L, D, N)

        Returns:
            gradA : (B, L, D, N), gradX : (B, L, D, N)
        """
        A_in, X = ctx.saved_tensors

        L = grad_output_in.size(1)

        # Cloning is required because of the in-place operations.
        if L == npo2(L):
            grad_output = grad_output_in.clone()
        else:
            grad_output = pad_npo2(grad_output_in)  # (B, npo2(L), D, N)
            A_in = pad_npo2(A_in)                   # (B, npo2(L), D, N)

        # Prepare the tensors.
        grad_output = grad_output.transpose(2, 1)
        A_in = A_in.transpose(2, 1)  # (B, D, npo2(L), N)
        A = torch.nn.functional.pad(A_in[:, :, 1:], (0, 0, 0, 1))  # shift left by 1

        # Reverse parallel scan (modifies grad_output in place).
        PScan.pscan_rev(A, grad_output)

        Q = torch.zeros_like(X)
        Q[:, :, 1:].add_(X[:, :, :-1] * grad_output[:, :, 1:])

        return Q.transpose(2, 1)[:, :L], grad_output.transpose(2, 1)[:, :L]


pscan = PScan.apply
