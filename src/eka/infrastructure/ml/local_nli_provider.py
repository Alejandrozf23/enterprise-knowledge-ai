"""Optional local FP32 NLI adapter; importing this module is lightweight."""
import re
from eka.evaluation.generative_models import NLIPair, NLIPrediction

MODEL_NAME = 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli'


class LocalNLIProvider:
    def __init__(self, *, revision, batch_size=4, max_length=512, local_files_only=True):
        if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('revision must be a full SHA')
        if type(batch_size) is not int or batch_size <= 0 or type(max_length) is not int or not 1 <= max_length <= 512:
            raise ValueError('invalid batch size or token limit')
        if type(local_files_only) is not bool:
            raise TypeError('local_files_only must be boolean')
        self._revision, self._batch_size, self._max_length = revision, batch_size, max_length
        self._local_files_only = local_files_only
        self._runtime = None

    @property
    def model_id(self):
        return f'{MODEL_NAME}@{self._revision}:cpu:fp32:max{self._max_length}'

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        kwargs = dict(revision=self._revision, trust_remote_code=False, local_files_only=self._local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, **kwargs)
        model = model.to(device='cpu', dtype=torch.float32)
        model.eval()
        labels = {int(k): str(v).lower() for k,v in model.config.id2label.items()}
        if set(labels) != {0,1,2} or set(labels.values()) != {'entailment','neutral','contradiction'}:
            raise ValueError('unexpected NLI labels')
        return torch, tokenizer, model, {v:k for k,v in labels.items()}

    def predict(self, pairs):
        if not isinstance(pairs, tuple) or any(not isinstance(p, NLIPair) for p in pairs):
            raise TypeError('pairs must be tuple of NLIPair')
        if not pairs:
            return ()
        if self._runtime is None:
            self._runtime = self._load()
        torch, tokenizer, model, labels = self._runtime
        result = []
        for start in range(0,len(pairs),self._batch_size):
            batch = pairs[start:start+self._batch_size]
            inputs = tokenizer([p.premise for p in batch], [p.hypothesis for p in batch],
                               padding=True, truncation=False, return_tensors='pt')
            if inputs['input_ids'].shape[1] > min(self._max_length,model.config.max_position_embeddings):
                raise ValueError('NLI pair exceeds token limit')
            with torch.inference_mode():
                logits = model(**inputs).logits
                if logits.shape != (len(batch),3) or not torch.isfinite(logits).all().item():
                    raise ValueError('invalid NLI logits')
                probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
            for row in probabilities.tolist():
                result.append(NLIPrediction(**{label:row[index] for label,index in labels.items()}))
        return tuple(result)
