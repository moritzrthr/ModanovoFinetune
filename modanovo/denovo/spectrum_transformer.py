import torch

from . import PeakEncoder

class DanielasSpectrumEncoder(torch.nn.Module):
    """A Transformer encoder for input mass spectra.

    Parameters
    ----------
    d_model : int, optional
        The latent dimensionality to represent peaks in the mass spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``d_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    peak_encoder : bool, optional
        Use positional encodings m/z values of each peak.
    dim_intensity: int or None, optional
        The number of features to use for encoding peak intensity.
        The remaining (``d_model - dim_intensity``) are reserved for
        encoding the m/z value.
    """

    def __init__(
        self,
        d_model=128,
        n_head=8,
        dim_feedforward=1024,
        n_layers=1,
        dropout=0,
        peak_encoder=True,
        dim_intensity=None,
        tmt_encoder_conditioning: bool = False,
    ):
        """Initialize a SpectrumEncoder"""
        super().__init__()

        self.latent_base = torch.nn.Parameter(torch.randn(1, 1, d_model))
        self.tmt_encoder_conditioning = tmt_encoder_conditioning
        if self.tmt_encoder_conditioning:
            self.tmt_encoder = torch.nn.Embedding(2, d_model)

        if peak_encoder:
            self.peak_encoder = PeakEncoder(
                d_model,
                dim_intensity=dim_intensity,
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, d_model)

        # The Transformer layers:
        layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )

        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

    def forward(self, spectra, tmt: torch.Tensor | None = None):
        """The forward pass.

        Parameters
        ----------
        mz_array : torch.Tensor of shape (n_spectra, n_peaks)
            The zero-padded m/z dimension for a batch of mass spectra.
        intensity_array : torch.Tensor of shape (n_spectra, n_peaks)
            The zero-padded intensity dimension for a batch of mass spectra.
            
        Returns
        -------
        latent : torch.Tensor of shape (n_spectra, n_peaks + 1, d_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in X.
        """
        #spectra = torch.stack([mz_array, intensity_array], dim=2)
        n_batch = spectra.shape[0]

        zeros = ~spectra.sum(dim=2).bool()
        mask = [
            torch.tensor([[False]] * n_batch).type_as(zeros),
            zeros,
        ]
        mask = torch.cat(mask, dim=1)
        peaks = self.peak_encoder(spectra)

        # Add the spectrum representation to each input:
        latent_spectra = self.latent_base.expand(n_batch, -1, -1)

        if self.tmt_encoder_conditioning and tmt is not None:
            if tmt.dtype != torch.long:
                tmt = tmt.to(torch.long)
            tmt = tmt.to(self.device)
            tmt_embedding = self.tmt_encoder(tmt)
            latent_spectra = latent_spectra + tmt_embedding[:, None, :]

        peaks = torch.cat([latent_spectra, peaks], dim=1)
        return self.transformer_encoder(peaks, src_key_padding_mask=mask), mask
    
    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device

