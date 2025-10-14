import os
import regex as re
import multiprocessing as mp

from typing import BinaryIO, Counter, List
from collections import Counter
from tqdm import trange

from .util import convert_token_for_save


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

num_processes = min(128, mp.cpu_count())
MAX_VOCAB_SIZE = 10000

vocab = {i: bytes([i]) for i in range(256)}

special_vocab = ['<|endoftext|>']
for i, special_token in enumerate(special_vocab):
    vocab[256 + i] = special_token.encode('utf-8')

extend_vocab_size = MAX_VOCAB_SIZE - len(vocab)


def find_chunk_boundaries(file: BinaryIO, desired_num_chunks: int, split_special_token: bytes) -> List[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size) 

            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def count_word_freq(args):
    data_file, start, end = args
    word_freq = Counter()

    with open(data_file, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        pattern = re.compile(PAT)
        sentences = chunk.split('<|endoftext|>')
        for sent in sentences:
            if sent.strip(): 
                words = pattern.findall(sent)
                word_freq.update(words)

    return word_freq


def build_vocab(data_file: str, merges_file: str, vocab_file: str):
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"数据文件不存在: {data_file}")

    os.makedirs(os.path.dirname(merges_file), exist_ok=True)
    os.makedirs(os.path.dirname(vocab_file), exist_ok=True)

    print(f"开始处理文件: {data_file}")
    with open(data_file, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
    chunk_args = [(data_file, start, end) for start, end in zip(boundaries[:-1], boundaries[1:])]

    with mp.Pool(processes=num_processes) as pool:
        word_freq_counters = pool.map(count_word_freq, chunk_args)

    word_freq = Counter()
    for word_freq_counter in word_freq_counters:
        word_freq.update(word_freq_counter)

    words, freqs = zip(*word_freq.items())
    words = [list(w.encode('utf-8')) for w in words]

    merge_pair = []
    for it in trange(1, extend_vocab_size + 1):
        bytes_pair_freq_counter = Counter()
        for word, freq in zip(words, freqs):
            for i in range(len(word) - 1):
                bytes_pair_freq_counter.update({(word[i], word[i + 1]): freq})
        bytes_pair, _ = bytes_pair_freq_counter.most_common(1)[0]

        new_token = vocab[bytes_pair[0]] + vocab[bytes_pair[1]]
        new_token_id = len(vocab)
        vocab[new_token_id] = new_token

        for i, word in enumerate(words):
            j = 0
            while j < len(word) - 1:
                if word[j] == bytes_pair[0] and word[j + 1] == bytes_pair[1]:
                    word[j] = new_token_id
                    word.pop(j + 1)
                j += 1
        
        merge_pair.append((vocab[bytes_pair[0]], vocab[bytes_pair[1]]))

    with open(merges_file, 'w') as f:
        for pair in merge_pair:
            f.write(f"{convert_token_for_save(pair[0])} {convert_token_for_save(pair[1])}\n")

    with open(vocab_file, 'w') as f:
        for _, token_bytes in vocab.items():
            f.write(f"{convert_token_for_save(token_bytes)}\n")


if __name__ == '__main__':
    data_filename = "data/TinyStories-train.txt"
    merges_filename = "data/merges.txt"
    vocab_filename = "data/vocab.txt"

    build_vocab(data_filename, merges_filename, vocab_filename)
