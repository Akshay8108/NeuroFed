import torch
from torch import nn

class EEGModel(nn.Module):
    """Two LSTM streams: raw EEG and a derived spectral representation.
    Optional synchronized auxiliary features (e.g. audio embeddings) form a third stream.
    """
    def __init__(self, channels=3, hidden=24, aux_dim=0):
        super().__init__()
        self.channels, self.hidden, self.aux_dim = channels, hidden, aux_dim
        self.temporal = nn.LSTM(channels, hidden, batch_first=True)
        self.spectral = nn.LSTM(channels, hidden, batch_first=True)
        self.auxiliary = nn.LSTM(aux_dim, hidden, batch_first=True) if aux_dim else None
        self.head = nn.Sequential(nn.Linear(hidden * (3 if aux_dim else 2), hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, eeg, aux=None):
        # eeg: [batch, time, channels]; FFT magnitude along the time axis.
        spec = torch.log1p(torch.fft.rfft(eeg, dim=1).abs())
        _, (a, _) = self.temporal(eeg)
        _, (b, _) = self.spectral(spec)
        streams = [a[-1], b[-1]]
        if self.auxiliary is not None:
            if aux is None:
                raise ValueError('Auxiliary features required by this model')
            _, (c, _) = self.auxiliary(aux)
            streams.append(c[-1])
        return self.head(torch.cat(streams, dim=1))
