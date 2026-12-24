"""PTT 電影版資料：清理、斷詞、判斷片名、中文停用詞與否定詞。"""
import re
import time
import zipfile
from collections import defaultdict

import jieba
from opencc import OpenCC

from pipeline import DATA, MARK, mark_negation

PTT = DATA / "ptt"
STOPWORD_FILES = ["cn", "hit", "baidu", "scu"]
NEGATIONS = set("不 沒 沒有 別 未 無 非 並非 無法 不是 不會 不能 不要 不夠 不再 不敢 不太 不大 不可 不必 不用 不想 "
                "不該 不算 不像 不曾 不至於 不得 不怎麼 未必 從未 未曾 不見得".split())
SCOPE_END = set("，。；：！？、（）「」『』《》…,.;:!?()\"~～\n")
WORD = re.compile(r"[\u4e00-\u9fffa-z0-9]")

POSTED_AT = re.compile(r"時間\s*\w{3} \w{3}\s+\d+ [\d:]+ \d{4}")
TITLE_TAG = re.compile(r"[\[［【(（]\s*([^\]］】)）]*?雷[^\]］】)）]*)")
NOT_WRITTEN_BY_AUTHOR = re.compile(r"\s*(>|:\s|※|◆|推 |→ |噓 )")
LABEL_WORDS = re.compile(r"[超極普微小大半爆]*[好負壞]+\s*雷文?|[\[［【][^\]］】]{0,8}雷[^\]］】]{0,4}[\]］】]")
GENERIC_TITLE_WORDS = re.compile(
    r"觀後感|心得|感想|影評|觀後|電影|微雷|有雷|推薦|好看|難看|不好看|值得|一部|真的|個人|小小|短評|劇情|結局|導演|"
    r"首映|試映|特映|關於|為什麼|我的|the|and|movie")


def clean_body(text):
    """去掉簽名檔、引文、推文、網址和標籤字眼，並接回 PTT 的硬換行。"""
    text = text.split("※ 發信站")[0]
    if "\n--" in text:
        text = text[:text.rindex("\n--")]
    text = "\n".join(line for line in text.split("\n") if not NOT_WRITTEN_BY_AUTHOR.match(line))
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff，、])\n(?=[\u4e00-\u9fff])", "", text)
    return LABEL_WORDS.sub("", text)


def label_matches(title, positive):
    hit = TITLE_TAG.search(title)
    tag = re.sub(r"\s", "", hit[1]) if hit else ""
    if positive:
        return "好雷" in tag and "負" not in tag
    return "負雷" in tag and "無" not in tag


def segment(text):
    return [w if w == "\n" else w.strip().lower() for w in jieba.lcut(text) if w.strip() or w == "\n"]


def load_posts():
    jieba.setLogLevel(60)
    jieba.set_dictionary(str(PTT / "dict.txt.big"))
    posts, seen = [], set()
    for label, name in ((1, "POSITIVE"), (0, "NEGATIVE")):
        with zipfile.ZipFile(PTT / f"PTT_movie_review_{name}.zip") as archive:
            for info in sorted(archive.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                text = archive.read(info).decode("utf-8", "replace")
                posted = POSTED_AT.search(text)
                if not posted:
                    continue
                header, body = text[:posted.start()], clean_body(text[posted.end():])
                title = header.partition("標題")[2]
                characters = re.sub(r"\W", "", body)
                if not label_matches(title, bool(label)) or len(characters) < 30 or characters in seen:
                    continue
                seen.add(characters)
                author = re.search(r"作者\s*(\w+)", header)
                timestamp = int(re.search(r"M\.(\d+)\.", info.filename)[1])
                posted_on = time.gmtime(timestamp)
                posts.append({"label": label, "title": title, "tokens": segment(body),
                              "author": author[1] if author else info.filename,
                              "time": timestamp, "quarter": (posted_on.tm_year, (posted_on.tm_mon + 2) // 3)})
    return posts


def film_groups(posts):
    """標題共用片名片段的文章歸為同一組。片段要集中在 200 天內出現，否則視為一般用語。"""
    members = defaultdict(set)
    for i, post in enumerate(posts):
        title = re.sub(r"[\[［【(（][^\]］】)）]*雷[^\]］】)）]*[\]］】)）]", "", post["title"]).lower()
        title = GENERIC_TITLE_WORDS.sub("|", title)
        for run in re.findall(r"[\u4e00-\u9fff]{3,}", title):
            for start in range(len(run) - 2):
                members[run[start:start + 3]].add(i)
        for word in re.findall(r"[a-z]{4,}", title) + re.findall(r"[《〈「『<【]([\u4e00-\u9fff]{2})[》〉」』>】]", title):
            members[word].add(i)

    parent = list(range(len(posts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for indices in members.values():
        indices = sorted(indices)
        times, trim = sorted(posts[i]["time"] for i in indices), len(indices) // 10
        if times[-1 - trim] - times[trim] <= 200 * 86400:
            for i in indices[1:]:
                parent[root(i)] = root(indices[0])
    return [root(i) for i in range(len(posts))]


def load_stopwords():
    """合併四份公開的簡體清單並轉成繁體，補上清單缺少的「沒」「未」。"""
    convert = OpenCC("s2tw").convert
    words = {convert(line.strip()) for name in STOPWORD_FILES
             for line in (PTT / "stopwords" / f"{name}_stopwords.txt").read_text(encoding="utf-8").splitlines()}
    return words | {"沒", "未"}


def preprocess(token_lists, stop=None, limit=None):
    """參數意義跟 pipeline.preprocess 相同。"""
    stopwords = load_stopwords() if stop else set()
    if stop == "keep_negation":
        stopwords -= NEGATIONS
    documents = []
    for tokens in token_lists:
        if limit is not None:
            tokens = mark_negation(tokens, limit, NEGATIONS.__contains__, lambda w: w[0] in SCOPE_END, WORD.search)
        documents.append([t for t in tokens if WORD.search(t) and t.removeprefix(MARK) not in stopwords])
    return documents
