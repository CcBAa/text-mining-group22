"""PTT 電影版資料：清理、斷詞、判斷片名、中文停用詞與否定詞。"""
import re
import time
import zipfile
from collections import Counter, defaultdict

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
TAG_IN_TITLE = re.compile(r"[\[［【(（][^\]］】)）]*雷[^\]］】)）]*[\]］】)）]")
DIVIDER = re.compile(r"(?:^|\n)--[ \t]*(?=\n|$)")
SIGNATURE_LINES = 6
NOT_WRITTEN_BY_AUTHOR = re.compile(r"\s*(>|:\s|※|◆|推 |→ |噓 |Sent from )")
LABEL_WORDS = re.compile(r"[超極普微小大半爆]*[好負壞]+\s*雷文?|[\[［【][^\]］】]{0,8}雷[^\]］】]{0,4}[\]］】]")
GENERIC_TITLE_WORDS = re.compile(
    r"觀後感|心得|感想|影評|觀後|電影|微雷|有雷|推薦|好看|難看|不好看|值得|一部|真的|個人|小小|短評|劇情|結局|導演|"
    r"首映|試映|特映|關於|為什麼|我的|the|and|movie")


def remove_ending(text):
    """文章結尾是「--、簽名檔、--、※ 發信站」，沒有簽名檔就只有一個 --。簽名檔最多 6 行，更長的是作者自己畫的分隔線。"""
    text = text.split("※ 發信站")[0]
    lines = [line.span() for line in DIVIDER.finditer(text)]
    if not lines:
        return text
    end = lines[-1][0]
    if len(lines) > 1:
        start, after = lines[-2]
        if len(re.findall(r"\S.*", text[after:end])) <= SIGNATURE_LINES:
            end = start
    return text[:end]


def clean_body(text):
    """去掉簽名檔、引文、推文、網址和標籤字眼，並接回 PTT 的硬換行。"""
    text = remove_ending(text)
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
    """同一部電影的文章歸為同一組，回傳每篇的組別編號。

    片名從標題找：獨立成一段的中文、四個字的片段、四個字母以上的英文字。用到的文章要集中在 200 天內
    （不管頭尾各一成，五篇以上至少各一篇），否則視為一般用語。
    每篇文章歸給標題裡最多人用的片名；如果一半以上的文章同時用到更常見的片名，就當成同一部，例如「鋼鐵英雄」和「超人」。
    """
    titles = [GENERIC_TITLE_WORDS.sub("|", TAG_IN_TITLE.sub("", post["title"]).lower()) for post in posts]
    users, names = defaultdict(set), set()
    for i, title in enumerate(titles):
        for word in re.findall(r"[a-z]{4,}", title):
            users[word].add(i)
        for run in re.findall(r"[\u4e00-\u9fff]{2,}", title):
            names |= {run} | {run[start:start + 4] for start in range(len(run) - 3)}
    for name in names:
        users[name] = {i for i, title in enumerate(titles) if name in title}

    films = defaultdict(list)
    for name in sorted(users, key=lambda n: (-len(users[n]), -len(n), n)):
        indices = sorted(users[name])
        times, trim = sorted(posts[i]["time"] for i in indices), max(len(indices) // 10, len(indices) >= 5)
        if len(indices) < 2 or times[-1 - trim] - times[trim] > 200 * 86400:
            continue
        shared = Counter(film for i in indices for film in dict.fromkeys(films[i])).most_common(1)
        film = shared[0][0] if shared and shared[0][1] * 2 >= len(indices) else name
        for i in indices:
            films[i].append(film)
    numbers = {}
    return [numbers.setdefault(films[i][0] if films[i] else i, len(numbers)) for i in range(len(posts))]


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
