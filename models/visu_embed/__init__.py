"""Visual encoders used by TCSG."""

from torch import nn

from .rssam.base import RemoteSAM


def build_rsam(args, *, pretrained):
    model = RemoteSAM(
        args.imsize,
        args.bert_model,
        args.rsam_model if pretrained else None,
        pretrained=pretrained,
    )
    model.requires_grad_(False)
    # The outer train()/eval() call controls module mode, independently of gradients.
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            module.eval()
    return model
