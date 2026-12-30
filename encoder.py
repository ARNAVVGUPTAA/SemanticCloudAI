"""Local MiniLM inference and chunk pooling."""
import functools

import numpy as np


class MiniLM:
    def __init__(self,folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(folder/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256,stride=40)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(folder/'model.onnx'),options,providers=['CPUExecutionProvider'])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def embed(self,encoding):
        values = dict(input_ids=encoding.ids,attention_mask=encoding.attention_mask,
                      token_type_ids=encoding.type_ids)
        inputs = {key:np.array([values[key]],dtype=np.int64) for key in self.inputs}
        hidden = self.session.run(None,inputs)[0][0]
        vector = hidden[np.asarray(encoding.attention_mask,dtype=bool)].mean(axis=0)
        if vector.shape != (384,):
            raise ValueError('Expected MiniLM token embeddings')
        return vector / max(np.linalg.norm(vector),1e-9)

    @functools.lru_cache(128)
    def encode(self,text):
        return self.embed(self.tokenizer.encode(text))

    def chunks(self,text):
        first = self.tokenizer.encode(text)
        for part in [first,*first.overflowing]:
            yield self.embed(part)
