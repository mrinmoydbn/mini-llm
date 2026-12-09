import pytest

from mini_llm.tokenizer import SPECIAL_TOKENS, BPETokenizer

CORPUS = [
    "Hello, world! This is a small test.\n",
    "The small world is full of small stories.\n",
    "Hello, tokenizer! বাংলা 日本語 🐈\n",
]


@pytest.fixture(scope="module")
def tokenizer():
    return BPETokenizer.train(CORPUS, 320)


@pytest.mark.parametrize("text", [
    "", " \t\r\n \n", "  punctuation, yes!? -- 'quoted'  ", "বাংলা 日本語 🐈 e\u0301",
    "unseen: Ω\x00𐍈", "<|bos|>\n<|user|>hi<|assistant|>hello<|eos|><|pad|>",
])
def test_round_trip(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens(tokenizer):
    ids = [tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id,
           tokenizer.user_id, tokenizer.assistant_id]
    assert ids == list(range(5))
    for token, index in zip(SPECIAL_TOKENS, ids):
        assert tokenizer.encode(token) == [index]
    assert tokenizer.decode(ids, skip_special_tokens=True) == ""


def test_retraining_and_reload(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    retrained = BPETokenizer.train(reversed(CORPUS), 320)
    second_path = tmp_path / "again.json"
    retrained.save(second_path)
    assert path.read_bytes() == second_path.read_bytes()
    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tokenizer.vocab_size
    for line in CORPUS:
        assert loaded.encode(line) == tokenizer.encode(line)


def test_empty_corpus_can_encode_arbitrary_bytes():
    tokenizer = BPETokenizer.train([], 261)
    assert tokenizer.vocab_size == 261
    assert tokenizer.decode(tokenizer.encode("🐈")) == "🐈"
