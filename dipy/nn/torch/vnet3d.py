"""PyTorch version of the V-net of the EVAC+ model.

``dipy.nn.evac.EVACPlus`` builds it to run EVAC+ on a GPU. The CPU path never
imports this module, nor PyTorch.
"""

from dipy.utils.deprecator import warning_for_keywords
from dipy.utils.optpkg import optional_package

torch, have_torch, _ = optional_package("torch", min_version="2.2.0")
if have_torch:
    from torch.nn import (
        Conv3d,
        ConvTranspose3d,
        Dropout3d,
        LayerNorm,
        Module,
        ModuleList,
        ReLU,
        Softmax,
    )
else:

    class Module:
        pass


class MoveDimLayer(Module):
    """Layer to move a dimension of a tensor.

    Parameters
    ----------
    source_dim : int
        The dimension to move.
    dest_dim : int
        The dimension to move to.
    """

    def __init__(self, source_dim, dest_dim):
        super().__init__()
        self.source_dim = source_dim
        self.dest_dim = dest_dim

    def forward(self, x):
        """Forward pass of the MoveDimLayer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Tensor with moved dimension.
        """
        return torch.movedim(x, self.source_dim, self.dest_dim)


class ChannelSum(Module):
    """Layer to sum over the channel dimension."""

    def __init__(self):
        super().__init__()

    def forward(self, inputs):
        """Forward pass of the ChannelSum layer.

        Parameters
        ----------
        inputs : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Summed tensor over the channel dimension.
        """
        return torch.sum(inputs, dim=1, keepdim=True)


class Add(Module):
    """Layer to add two tensors."""

    def __init__(self):
        super().__init__()

    def forward(self, x, passed):
        """Forward pass of the Add layer.

        Parameters
        ----------
        x : torch.Tensor
            First input tensor.
        passed : torch.Tensor
            Second input tensor.

        Returns
        -------
        torch.Tensor
            Sum of the two input tensors.
        """
        return x + passed


class Block(Module):
    """Building block for the EVAC+ model.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Size of the convolutional kernel.
    strides : int
        Stride of the convolution.
    padding : int
        Padding of the convolution.
    drop_r : float
        Dropout rate.
    n_layers : int
        Number of convolutional layers in the block.
    passed_channel : int, optional
        Number of channels in the skipped connection.
    layer_type : str, optional
        Type of the block: 'down', 'up', or 'none'.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        strides,
        padding,
        drop_r,
        n_layers,
        *,
        passed_channel=1,
        layer_type="down",
    ):
        super().__init__()
        self.n_layers = n_layers
        self.layer_list = ModuleList()
        self.layer_list2 = ModuleList()

        cur_channel = in_channels
        for _ in range(n_layers):
            self.layer_list.append(
                Conv3d(
                    cur_channel,
                    out_channels,
                    kernel_size,
                    stride=strides,
                    padding=padding,
                )
            )
            cur_channel = out_channels
            self.layer_list.append(Dropout3d(drop_r))
            self.layer_list.append(MoveDimLayer(1, -1))
            self.layer_list.append(LayerNorm(out_channels))
            self.layer_list.append(MoveDimLayer(-1, 1))
            self.layer_list.append(ReLU())

        if layer_type == "down":
            self.layer_list2.append(Conv3d(in_channels, 1, 2, stride=2, padding=0))
            self.layer_list2.append(ReLU())
        elif layer_type == "up":
            self.layer_list2.append(
                ConvTranspose3d(passed_channel, 1, 2, stride=2, padding=0)
            )
            self.layer_list2.append(ReLU())

        self.channel_sum = ChannelSum()
        self.add = Add()

    def forward(self, input, passed):
        """Forward pass of the Block.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor.
        passed : torch.Tensor
            Tensor from skipped connection.

        Returns
        -------
        fwd : torch.Tensor
            Output of the convolutional layers after adding the passed tensor.
        x : torch.Tensor
            Output of the downsampling or upsampling layer.
        """
        x = input
        for layer in self.layer_list:
            x = layer(x)

        x = self.channel_sum(x)
        fwd = self.add(x, passed)
        x = fwd

        for layer in self.layer_list2:
            x = layer(x)

        return fwd, x


class Model(Module):
    """The Model class for the EVAC+ architecture.

    Parameters
    ----------
    model_scale : int, optional
        The scale of the model.
    """

    @warning_for_keywords(from_version="1.13.0")
    def __init__(self, *, model_scale=16):
        super().__init__()

        # Block structure
        self.block1 = Block(
            1, model_scale, kernel_size=5, strides=1, padding=2, drop_r=0.2, n_layers=1
        )
        self.block2 = Block(
            2,
            model_scale * 2,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=2,
        )
        self.block3 = Block(
            2,
            model_scale * 4,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=3,
        )
        self.block4 = Block(
            2,
            model_scale * 8,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=3,
        )
        self.block5 = Block(
            2,
            model_scale * 16,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=3,
            passed_channel=2,
            layer_type="up",
        )

        # Upsample/decoder blocks
        self.up_block1 = Block(
            3,
            model_scale * 8,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=3,
            passed_channel=1,
            layer_type="up",
        )
        self.up_block2 = Block(
            3,
            model_scale * 4,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=3,
            passed_channel=1,
            layer_type="up",
        )
        self.up_block3 = Block(
            3,
            model_scale * 2,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=2,
            passed_channel=1,
            layer_type="up",
        )
        self.up_block4 = Block(
            2,
            model_scale,
            kernel_size=5,
            strides=1,
            padding=2,
            drop_r=0.5,
            n_layers=1,
            passed_channel=1,
            layer_type="none",
        )

        self.conv_pred = Conv3d(1, 2, 1, padding=0)
        self.softmax = Softmax(dim=1)

    def forward(self, inputs, raw_input_2, raw_input_3, raw_input_4, raw_input_5):
        """Forward pass of the EVAC+ model.

        Parameters
        ----------
        inputs : torch.Tensor
            Main input tensor.
        raw_input_2 : torch.Tensor
            Multi-resolution input tensor at scale 2.
        raw_input_3 : torch.Tensor
            Multi-resolution input tensor at scale 4.
        raw_input_4 : torch.Tensor
            Multi-resolution input tensor at scale 8.
        raw_input_5 : torch.Tensor
            Multi-resolution input tensor at scale 16.

        Returns
        -------
        torch.Tensor
            Predicted brain mask probability map.
        """
        fwd1, x = self.block1(inputs, inputs)
        x = torch.cat([x, raw_input_2], dim=1)

        fwd2, x = self.block2(x, x)
        x = torch.cat([x, raw_input_3], dim=1)

        fwd3, x = self.block3(x, x)
        x = torch.cat([x, raw_input_4], dim=1)

        fwd4, x = self.block4(x, x)
        x = torch.cat([x, raw_input_5], dim=1)

        # Decoding path
        _, up = self.block5(x, x)
        x = torch.cat([fwd4, up], dim=1)

        _, up = self.up_block1(x, up)
        x = torch.cat([fwd3, up], dim=1)

        _, up = self.up_block2(x, up)
        x = torch.cat([fwd2, up], dim=1)

        _, up = self.up_block3(x, up)
        x = torch.cat([fwd1, up], dim=1)

        _, pred = self.up_block4(x, up)

        pred = self.conv_pred(pred)
        output = self.softmax(pred)

        return output
