import torch


def explain(model,x,aux=None):
    """Gradient × input attribution of predicted-class logit, reduced over time."""
    model.eval(); x=x.detach().clone().requires_grad_(True)
    # CPU LSTM gradients with eval mode; no parameter gradient accumulation.
    logits=model(x,aux); index=int(logits.argmax(1)[0]); grad,=torch.autograd.grad(logits[0,index],x)
    values=(grad*x).abs().mean(dim=1)[0].detach(); total=values.sum()
    scores=(values/total if total>0 else values).tolist()
    return {'class_index':index,'scores':scores,'method':'absolute gradient × input, normalized across EEG channels'}
