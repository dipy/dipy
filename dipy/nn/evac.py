#!/usr/bin/python
"""Class and helper functions for fitting the EVAC+ model.

Inference runs on the CPU with a compiled kernel that needs no deep learning
framework, or with PyTorch on a GPU.
"""

import numpy as np

from dipy.align.reslice import reslice
from dipy.data import get_fnames
from dipy.nn.utils import (
    load_state_dict,
    normalize,
    recover_img,
    set_logger_level,
    torch_gpu_device,
    transform_img,
)
from dipy.nn.vnet3d import DEPTH, evac_forward_cpu, pack_evac_weights
from dipy.segment.utils import remove_holes_and_islands
from dipy.utils.deprecator import deprecated_params
from dipy.utils.logging import get_logger
from dipy.utils.optpkg import lazy_import

torch_utils = lazy_import("dipy.nn.torch.utils")
torch_vnet3d = lazy_import("dipy.nn.torch.vnet3d")

logger = get_logger(name="dipy.nn")

DEVICES = ("auto", "cpu", "cuda")


def prepare_img(image):
    """Build the multi-resolution input of EVAC+.

    Parameters
    ----------
    image : np.ndarray (D, H, W, batch)
        Input volumes. D, H and W should be multiples of 16.

    Returns
    -------
    input_data : list of np.ndarray
        The volumes, then the volumes resampled at 2, 4, 8 and 16 times their
        voxel size, each of shape (batch, 1, D', H', W') and float32.
    """
    levels = [image] + [
        reslice(image, np.eye(4), (1, 1, 1), new_zooms=(2**i,) * 3)[0]
        for i in range(1, DEPTH + 1)
    ]
    return [
        np.ascontiguousarray(np.moveaxis(level, -1, 0)[:, None], dtype=np.float32)
        for level in levels
    ]


class EVACPlus:
    """This class is intended for the EVAC+ model.

    The EVAC+ model :footcite:p:`Park2024` is a deep learning neural network for
    brain extraction. It uses a V-net architecture combined with
    multi-resolution input data, an additional conditional random field (CRF)
    recurrent layer and supplementary Dice loss term for this recurrent layer.

    Inference runs on the CPU with a compiled kernel that needs no deep
    learning framework, or with PyTorch on a GPU.

    References
    ----------
    .. footbibliography::
    """

    @deprecated_params("use_cuda", since="1.13", until="1.15")
    def __init__(
        self, *, verbose=False, use_cuda=None, device="auto", num_threads=None
    ):
        """Model initialization

        The model was pre-trained for usage on brain extraction of T1 images,
        and is designed to take as input a T1 weighted image. The default
        weights are loaded at initialization. Other weights can be loaded
        with ``load_model_weights``.

        Parameters
        ----------
        verbose : bool, optional
            Whether to show information about the processing.
        use_cuda : bool, optional
            .. deprecated:: 1.13.0
               Use ``device='cuda'`` instead. This parameter will be removed
               in 1.15.0.

            Same as ``device='cuda'``. It cannot be combined with
            ``device='cpu'``.
        device : {'auto', 'cpu', 'cuda'}, optional
            Where to run the network.

            - 'auto': CUDA if PyTorch finds an NVIDIA GPU, otherwise the CPU.
            - 'cpu': compiled CPU kernel, which needs no extra package.
            - 'cuda': PyTorch on CUDA, or on the Apple MPS GPU.

            If the requested GPU is not available, the CPU is used.
        num_threads : int, optional
            Number of threads to use on the CPU. If None, the value of the
            ``OMP_NUM_THREADS`` environment variable is used if set, otherwise
            all available cores. If < 0, the maximal number of threads minus
            $|num_threads + 1|$ is used (enter -1 to use as many threads as
            possible). 0 raises an error. The matrix products use the threads
            of the BLAS library.
        """
        if device not in DEVICES:
            raise ValueError(f"device should be one of {DEVICES}, got {device!r}")
        if use_cuda and device == "cpu":
            raise ValueError("use_cuda=True conflicts with device='cpu'")
        if use_cuda:
            device = "cuda"
        log_level = "INFO" if verbose else "CRITICAL"
        set_logger_level(log_level, logger)

        self.num_threads = num_threads
        self.torch_device = torch_gpu_device(device)
        if self.torch_device is not None:
            self.device = self.torch_device.type
        else:
            if device == "cuda":
                logger.warning("No GPU found by PyTorch, switching to CPU")
            self.device = "cpu"
        logger.info(f"EVAC+ runs on {self.device}")

        self.network = None
        self.fetch_default_weights()

    def fetch_default_weights(self):
        """Load the model pre-training weights to use for the fitting.

        While the user can load different weights, the function
        is mainly intended for the class function 'predict'.
        """
        fetch_model_weights_path = get_fnames(name="evac_default_torch_weights")
        self.load_model_weights(fetch_model_weights_path)

    def load_model_weights(self, weights_path):
        """Load the custom pre-training weights to use for the fitting.

        Parameters
        ----------
        weights_path : str or Path
            Path to the file containing the weights (pth, saved by Pytorch)
        """
        try:
            state = load_state_dict(weights_path)
            if self.torch_device is None:
                self.network = pack_evac_weights(state)
            else:
                scale = state["block1.layer_list.0.weight"].shape[0]
                self.network = torch_utils.load_torch_model(
                    torch_vnet3d.Model(model_scale=scale), state, self.torch_device
                )
        except (KeyError, RuntimeError, ValueError) as e:
            raise ValueError(
                "Expected input for the provided model weights "
                "do not match the declared model"
            ) from e

    def _predict(self, inputs):
        """Compute the brain probability of a batch.

        Parameters
        ----------
        inputs : list of np.ndarray
            Output of ``prepare_img``.

        Returns
        -------
        np.ndarray (batch, D, H, W)
            Brain probability.
        """
        if isinstance(self.network, dict):
            return np.stack(
                [
                    evac_forward_cpu(
                        [level[i, 0] for level in inputs],
                        self.network,
                        num_threads=self.num_threads,
                    )[0]
                    for i in range(len(inputs[0]))
                ]
            )
        return torch_utils.run_torch_model(self.network, *inputs)[:, 0]

    def predict(
        self,
        T1,
        affine,
        *,
        batch_size=None,
        return_prob=False,
        finalize_mask=True,
    ):
        """Wrapper function to facilitate prediction of larger dataset.

        Parameters
        ----------
        T1 : np.ndarray or list of np.ndarray
            For a single image, input should be a 3D array.
            If multiple images, it should be a a list or tuple.
        affine : np.ndarray (4, 4) or (batch, 4, 4)
            or list of np.ndarrays with len of batch
            Affine matrix for the T1 image. Should have
            batch dimension if T1 has one.
        batch_size : int, optional
            Number of images per prediction pass. Only available if data
            is provided with a batch dimension.
            Consider lowering it if you get an out of memory error.
            Increase it if you want it to be faster and have a lot of data.
            If None, batch_size will be set to 1 if the provided image
            has a batch dimension. On the CPU, the images are processed one
            at a time.
        return_prob : bool, optional
            Whether to return the probability map instead of a
            binary mask. Useful for testing.
        finalize_mask : bool, optional
            Whether to remove potential holes or islands.
            Useful for solving minor errors.

        Returns
        -------
        pred_output : np.ndarray (...) or (batch, ...)
            Predicted brain mask
        """
        affine = np.array(affine)

        if isinstance(T1, (list, tuple)):
            dim = 4
            T1 = np.array(T1)
        elif len(T1.shape) == 3:
            dim = 3
            if batch_size is not None:
                logger.warning(
                    "Batch size specified, but not used due to the input not having "
                    "a batch dimension"
                )

            T1 = np.expand_dims(T1, 0)
            affine = np.expand_dims(affine, 0)
        else:
            raise ValueError(
                "T1 data should be a np.ndarray of dimension 3 or a list/tuple of it"
            )
        if batch_size is None:
            batch_size = 1

        input_data = np.zeros((128, 128, 128, len(T1)))
        params_list = []

        # Normalize the data.
        for i, T1_img in enumerate(T1):
            t_img, params = transform_img(
                T1_img,
                affine[i],
                target_voxsize=(2.0, 2.0, 2.0),
                final_size=(128, 128, 128),
                order=3,
            )
            min_v, max_v = np.percentile(t_img, (0.5, 99.5))
            t_img = normalize(t_img, min_v=min_v, max_v=max_v, new_min=0, new_max=1)
            input_data[..., i] = t_img
            params_list.append(params)

        prediction = np.zeros((len(T1), 128, 128, 128), dtype=np.float32)
        for start in range(0, len(T1), batch_size):
            batch = slice(start, start + batch_size)
            prediction[batch] = self._predict(prepare_img(input_data[..., batch]))

        output_mask = []
        for i in range(len(T1)):
            output = recover_img(prediction[i], params_list[i])
            if not return_prob:
                output = np.where(output >= 0.5, 1, 0)
                if finalize_mask:
                    output = remove_holes_and_islands(output, slice_wise=True)
            output_mask.append(output)

        if dim == 3:
            output_mask = output_mask[0]

        output_mask = np.array(output_mask)
        return output_mask
