
def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(x) for x in cs]
    return dict(zip(bs, cs))


byte_encoder = bytes_to_unicode()
byte_decoder = {v: k for k, v in byte_encoder.items()}


def convert_token_for_save(token_bytes: bytes) -> str:
    token_bytes = list(token_bytes)
    token_str = ""
    for ch in token_bytes:
        token_str += byte_encoder[ch]
    return token_str


def convert_token_for_load(token_str: str) -> bytes:
    token_bytes = []
    for ch in token_str:
        token_bytes.append(byte_decoder[ch])
    return bytes(token_bytes)
