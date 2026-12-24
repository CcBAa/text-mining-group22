"""影評清理比較：輸入一句英文影評，看兩種清理方式留下哪些字、兩個分類器怎麼判斷。

執行後用瀏覽器打開 http://localhost:8000。第一次會先訓練模型，大約一分鐘。
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from imdb import CONFIGS, load_predictions
from pipeline import DATA, MIN_DF, MODELS, SRC, load_imdb, mark_negation, preprocess, tokenize

APPROACHES = {
    "stop-uni": ("常見的清理", "刪停用詞，只看單字"),
    "not5-bi": ("我們的做法", "停用詞全留，加 bigram，標否定詞後 5 個字"),
}
CACHE = DATA / "demo_models.joblib"
PORT = 8000
LONGEST_REVIEW = 20000


def split_options(name):
    options = dict(CONFIGS[name])
    return options.pop("ngram"), options


def train(token_lists, y, params):
    models = {}
    for name in APPROACHES:
        ngram, options = split_options(name)
        vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=MIN_DF, ngram_range=(1, ngram))
        x = vectorizer.fit_transform(" ".join(d) for d in preprocess(token_lists, **options))
        fitted = {m: make(params[name][m]).fit(x, y) for m, (make, _) in MODELS.items()}
        models[name] = vectorizer, vectorizer.get_feature_names_out(), fitted
    return models


def load_models():
    if not CACHE.exists():
        print("第一次使用，正在訓練模型……", flush=True)
        data, saved = load_imdb(), load_predictions()
        params = {name: {m: float(saved[name][f"{m}_param"]) for m in MODELS} for name in APPROACHES}
        joblib.dump(train([tokenize(r[1]) for r in data["train"]], np.array([r[2] for r in data["train"]]), params), CACHE)
    return joblib.load(CACHE)


def classify(text, models, top=4):
    tokens, answers = tokenize(text), []
    for name, (title, detail) in APPROACHES.items():
        _, options = split_options(name)
        vectorizer, vocabulary, fitted = models[name]
        x = vectorizer.transform([" ".join(preprocess([tokens], **options)[0])])
        marked = mark_negation(tokens, options["limit"]) if "limit" in options else tokens
        kept = preprocess([[t] for t in marked], stop=options.get("stop"))
        votes = x.data * fitted["SVM"].coef_[0][x.indices]
        strongest = np.argsort(-np.abs(votes))[:top]
        answers.append({
            "title": title, "detail": detail,
            "tokens": [{"text": t, "kept": bool(k)} for t, k in zip(marked, kept, strict=True)],
            "verdicts": {m: ("正評" if model.predict(x)[0] else "負評") if x.nnz else "看不出來"
                         for m, model in fitted.items()},
            "votes": [{"word": vocabulary[x.indices[i]], "value": round(float(votes[i]), 2)} for i in strongest],
        })
    return answers


class Handler(BaseHTTPRequestHandler):
    def reply(self, content_type, body):
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply("text/html", (SRC / "demo.html").read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        if self.path != "/classify" or size > LONGEST_REVIEW:
            self.send_error(400)
            return
        text = self.rfile.read(size).decode("utf-8", "replace")
        self.reply("application/json", json.dumps(classify(text, self.server.models), ensure_ascii=False).encode())

    def log_message(self, *_):
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.models = load_models()
    print(f"打開 http://localhost:{PORT}，按 Ctrl+C 結束", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
