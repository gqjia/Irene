import regex as re
from multiprocessing import Pool, cpu_count
from functools import partial

from tqdm import tqdm
from collections import defaultdict
from typing import Iterable, List, Dict, Tuple, Optional

from .util import convert_token_for_load


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _encode_sentence(sentence: str, merges: Dict[Tuple[int, int], int]) -> List[int]:
    ids = []
    words = re.findall(PAT, sentence)
    for word in words:
        word = list(word.encode('utf-8'))
        for (token_id1, token_id2), merged_token_id in merges.items():
            i = 0
            while i < len(word) - 1:
                if word[i] == token_id1 and word[i + 1] == token_id2:
                    word = word[:i] + [merged_token_id] + word[i+2:]
                else:
                    i += 1
        for token in word:
            ids.append(token)
    return ids


class Tokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]], special_tokens: Optional[List[str]] = None):
        self.vocab = vocab.copy()
        self.vocab_size = len(self.vocab)
        self.special_tokens = special_tokens or ['<|endoftext|>']
        for st in self.special_tokens:
            if st.encode('utf-8') not in self.vocab.values():
                self.vocab[self.vocab_size] = st.encode('utf-8')
                self.vocab_size += 1
        self.token_to_idx = {}
        for i, w in self.vocab.items():
            self.token_to_idx[w] = i
        self.merges = {(self.token_to_idx[token1], self.token_to_idx[token2]): self.token_to_idx[token1 + token2] for (token1, token2) in merges}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: Optional[List[str]] = None):
        vocab = defaultdict(bytes)
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f.readlines()):
                token_encoded = convert_token_for_load(line.strip())
                vocab[i] = token_encoded
        merges = []
        with open(merges_filepath, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                token_pair = line.strip().split()
                token1, token2 = convert_token_for_load(token_pair[0]), convert_token_for_load(token_pair[1])
                merges.append((token1, token2))
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str, add_eos: bool = False, parallel: bool = False, n_processes: int = None) -> List[int]:
        ids = []
        sentences = text.split('<|endoftext|>')
        
        if parallel and len(sentences) > 1:
            if n_processes is None:
                n_processes = min(cpu_count(), len(sentences))
            encode_func = partial(_encode_sentence, merges=self.merges)
            with Pool(processes=n_processes) as pool:
                sentence_ids = list(tqdm(
                    pool.imap(encode_func, sentences),
                    total=len(sentences),
                    desc=f"Encoding sentences (parallel, {n_processes} processes)"
                ))
            for sentence_id_list in sentence_ids:
                ids.extend(sentence_id_list)
                if add_eos:
                    ids.append(self.token_to_idx[b'<|endoftext|>'])
        else:
            for sentence in tqdm(sentences, total=len(sentences), desc="Encoding sentences"):
                words = re.findall(PAT, sentence)
                for word in words:
                    word = list(word.encode('utf-8'))
                    for (token_id1, token_id2), merged_token_id in self.merges.items():
                        i = 0
                        while i < len(word) - 1:
                            if word[i] == token_id1 and word[i + 1] == token_id2:
                                word = word[:i] + [merged_token_id] + word[i+2:]
                            else:
                                i += 1
                    for token in word:
                        ids.append(token)
                if add_eos:
                    ids.append(self.token_to_idx[b'<|endoftext|>'])
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[List[int]]:
        for text in iterable:
            yield self.encode(text)

    def decode(self, ids: List[int], remove_eos: bool = False) -> str:
        text = b""
        for id in ids:
            if remove_eos and id == self.token_to_idx[b'<|endoftext|>']:
                continue
            text += self.vocab[id]
        return text.decode('utf-8')


if __name__ == '__main__':
    import time
    
    tokenizer = Tokenizer.from_files(vocab_filepath="model/vocab.txt", merges_filepath="model/merges.txt", special_tokens=None)

    # 基本功能测试
    test_text = "Hello, world! This is a test."
    print(f"Original text: {test_text}")
    ids = tokenizer.encode(test_text)
    print(f"Encoded IDs: {ids}")
    decoded_text = tokenizer.decode(ids)
    print(f"Decoded text: {decoded_text}")
    print(f"Encode/Decode consistent: {test_text == decoded_text}")

    test_text2 = "this is beijing 中国 🌍  !"
    ids2 = tokenizer.encode(test_text2)
    decoded_text2 = tokenizer.decode(ids2)
    print(f"\nChinese/Emoji test: {test_text2}")
    print(f"Encoded: {ids2}")
    print(f"Decoded: {decoded_text2}")
    print(f"Consistent: {test_text2 == decoded_text2}")
    
    # 并行处理性能测试
    print("\n=== 并行处理性能测试 ===")
    # 创建包含多个句子的测试文本
    large_text = "<|endoftext|>".join([
        "This is sentence number {}. It contains some text for testing the parallel processing capabilities.".format(i)
        for i in range(100)
    ])
    
    print(f"测试文本包含 {len(large_text.split('<|endoftext|>'))} 个句子")
    
    # 串行处理
    start_time = time.time()
    ids_serial = tokenizer.encode(large_text, parallel=False)
    serial_time = time.time() - start_time
    print(f"串行处理时间: {serial_time:.3f}秒")
    
    # 并行处理
    start_time = time.time()
    ids_parallel = tokenizer.encode(large_text, parallel=True)
    parallel_time = time.time() - start_time
    print(f"并行处理时间: {parallel_time:.3f}秒")
    
    # 验证结果一致性
    print(f"结果一致性: {ids_serial == ids_parallel}")
    print(f"加速比: {serial_time/parallel_time:.2f}x")
