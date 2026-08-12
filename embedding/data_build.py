import json
import math
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential
from openai import OpenAI


# =========================
# 1. DeepSeek 配置
# =========================

API_KEY =1111

client = OpenAI(
    api_key=API_KEY.strip(),
    base_url="https://api.deepseek.com",
    timeout=90.0
)


MODEL_NAME = "deepseek-v4-flash"


# =========================
# 2. 路径配置
# =========================

data_dir = Path(r"D:\benteng_song\song_data\data_final")

input_path = data_dir / "song_id_mapping.csv"


output_path = data_dir / "song_id_mapping_style_mood_tags_deepseek.csv"


# =========================
# 3. 运行配置
# =========================

# 一批处理多少首歌
# 建议 20 或 30，太大容易 JSON 不稳定
BATCH_SIZE = 20

# 全量跑，所以这里保持 None
# 不要再用 TEST_LIMIT = 500
TEST_LIMIT = None

# 每次运行最多处理多少首歌
# 比如每天跑 1000 首，大概 15135 首需要 15 次左右
MAX_SONGS_PER_RUN = None

# 是否删除旧结果重新开始
# 第一次正式全量跑也建议 False，因为如果文件不存在，它会自动新建
# 只有你想完全重跑时，才改成 True
RESET_OUTPUT_ON_START = False

TEMPERATURE = 0.0

DEBUG_PRINT_RAW = False


# =========================
# 4. 固定标签体系
# =========================

STYLE_TAGS = [
    "流行",
    "民谣",
    "摇滚",
    "说唱",
    "电子",
    "DJ舞曲",
    "R&B",
    "国风古风",
    "经典老歌",
    "影视动漫",
    "轻音乐纯音乐",
    "其他"
]

MOOD_TAGS = [
    "欢快",
    "治愈",
    "安静",
    "伤感",
    "怀旧",
    "浪漫",
    "励志",
    "热血",
    "深情",
    "其他"
]


# =========================
# 5. Prompt
# =========================

SYSTEM_PROMPT = f"""
你是中文音乐推荐系统的歌曲标签标注助手。

请根据歌曲名和歌手名，为每首歌生成两个标签：
1. style_tag：歌曲风格
2. mood_tag：歌曲情绪

输入字段 song_artist 通常格式是：
“歌曲名 - 歌手名”
不是“歌手名 - 歌曲名”。

你必须输出 JSON，且必须只输出一个 JSON 对象。

可选 style_tag 只能从以下集合中选择：
{STYLE_TAGS}

可选 mood_tag 只能从以下集合中选择：
{MOOD_TAGS}

重要规则：
1. 每首歌只能输出 1 个 style_tag 和 1 个 mood_tag。
2. 不要输出时间、语种、节奏、能量、场景、置信度、解释。
3. 不能创造新标签。
4. 不能遗漏任何 item_id。
5. 不要返回多个 JSON。
6. 不要 Markdown。
7. 不要解释文字。
8. “其他”只能在完全无法判断时使用。
9. 不要因为不确定就默认输出“其他”。
10. 一批歌曲中，mood_tag=其他 的比例尽量不要超过 10%。
11. 一批歌曲中，style_tag=其他 的比例尽量不要超过 10%。

判断规则参考：
- 歌名或歌手含 DJ、Remix、Mix、Club、Dance，优先标为 DJ舞曲 或 电子。
- 歌手或歌名偏 Rap、HipHop、Trap、MC、OSN、Nova、Rapper、Freestyle，优先考虑 说唱。
- 偏 Soul、R&B、蓝调、都市情歌，优先考虑 R&B。
- 含 Piano、钢琴、纯音乐、轻音乐、Instrumental，优先考虑 轻音乐纯音乐。
- 含 OST、电影、电视剧、动漫、主题曲、插曲，优先考虑 影视动漫。
- 含 古风、中国风、国风、戏腔，优先考虑 国风古风。
- 明显年代歌曲、怀旧歌曲、老歌，优先考虑 经典老歌。
- 如果是普通有人声歌曲，不确定风格时优先标为 流行，不要轻易标为 其他。

情绪判断参考：
- 爱、恋、喜欢、心动、10000 hours、告白，优先 浪漫 或 深情。
- 忘、离开、眼泪、孤独、分手、遗憾、失眠、想你，优先 伤感 或 深情。
- 青春、17岁、回忆、从前、岁月，优先 怀旧。
- 梦想、勇敢、敢、加油、向前，优先 励志。
- 燃、战、英雄、孤勇者、热血，优先 热血。
- 快乐、开心、Girls Go Wild、舞曲、夜店、派对，优先 欢快。
- 安静、夜晚、月光、温柔，优先 安静 或 治愈。

参考示例：
输入：17岁 - 刘德华
输出：style_tag=流行，mood_tag=怀旧

输入：123木头人 - 黑Girl
输出：style_tag=流行，mood_tag=欢快

输入：成都 - 赵雷
输出：style_tag=民谣，mood_tag=怀旧

输入：海阔天空 - Beyond
输出：style_tag=摇滚，mood_tag=励志

输入：孤勇者 - 陈奕迅
输出：style_tag=流行，mood_tag=热血

输入：#敢 有色眼光 - 高尔宣 OSN
输出：style_tag=说唱，mood_tag=励志

输入：10,000 Hours - Dan + Shay / Justin Bieber
输出：style_tag=流行，mood_tag=浪漫

输入：(You Make The) Girls Go Wild! - The Lips
输出：style_tag=DJ舞曲，mood_tag=欢快

JSON 输出格式必须严格如下：
{{
  "results": [
    {{
      "item_id": 1,
      "style_tag": "流行",
      "mood_tag": "欢快"
    }}
  ]
}}
"""


def build_user_prompt(batch_df):
    songs = []

    for _, row in batch_df.iterrows():
        songs.append({
            "item_id": int(row["item_id"]),
            "song_artist": str(row["song_artist"])
        })

    prompt = {
        "task": "请为以下歌曲生成 style_tag 和 mood_tag，只返回 JSON",
        "songs": songs
    }

    return json.dumps(prompt, ensure_ascii=False)


# =========================
# 6. JSON 解析
# =========================

def extract_json(text):
    text = str(text).strip()

    if text.startswith("```json"):
        text = text.replace("```json", "", 1).strip()

    if text.startswith("```"):
        text = text.replace("```", "", 1).strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    try:
        data = json.loads(text)

        if isinstance(data, dict):
            if "results" in data:
                return data
            if "item_id" in data:
                return {"results": [data]}

        if isinstance(data, list):
            return {"results": data}

    except json.JSONDecodeError:
        pass

    first = text.find("{")
    last = text.rfind("}")

    if first != -1 and last != -1 and last > first:
        candidate = text[first:last + 1]
        data = json.loads(candidate)

        if isinstance(data, dict):
            if "results" in data:
                return data
            if "item_id" in data:
                return {"results": [data]}

        if isinstance(data, list):
            return {"results": data}

    raise ValueError(f"无法解析模型返回内容：\n{text}")


# =========================
# 7. 本地规则修正
# =========================

def clean_text(text):
    text = str(text).lower()
    text = text.replace("（", "(").replace("）", ")")
    return text


def infer_style_by_rule(song_artist, model_style):
    text = clean_text(song_artist)

    if any(k in text for k in [
        "dj", "remix", "mix", "club", "dance", "舞曲", "电音"
    ]):
        return "DJ舞曲"

    if any(k in text for k in [
        "rap", "hiphop", "hip-hop", "trap", "mc", "osn",
        "nova", "rapper", "freestyle"
    ]):
        return "说唱"

    if any(k in text for k in [
        "r&b", "soul", "somo", "rhythm"
    ]):
        return "R&B"

    if any(k in text for k in [
        "piano", "钢琴", "纯音乐", "轻音乐", "instrumental", "bgm"
    ]):
        return "轻音乐纯音乐"

    if any(k in text for k in [
        "ost", "主题曲", "插曲", "片尾曲", "片头曲", "电影", "电视剧",
        "动漫", "动画"
    ]):
        return "影视动漫"

    if any(k in text for k in [
        "古风", "国风", "中国风", "戏腔"
    ]):
        return "国风古风"

    if any(k in text for k in [
        "经典", "老歌", "怀旧", "粤语金曲"
    ]):
        return "经典老歌"

    if model_style == "其他":
        return "流行"

    return model_style


def infer_mood_by_rule(song_artist, model_mood):
    text = clean_text(song_artist)

    if any(k in text for k in [
        "wild", "happy", "girls go wild", "快乐", "开心", "甜", "舞",
        "party", "派对", "夜店", "转场", "气氛", "remix", "club", "dance"
    ]):
        return "欢快"

    if any(k in text for k in [
        "10000", "10,000", "hours", "love", "爱", "恋", "喜欢",
        "心动", "告白", "情人", "浪漫"
    ]):
        return "浪漫"

    if any(k in text for k in [
        "忘", "离开", "眼泪", "泪", "孤独", "分手", "遗憾",
        "失眠", "想你", "别", "痛", "伤", "哭"
    ]):
        return "伤感"

    if any(k in text for k in [
        "17岁", "青春", "回忆", "从前", "后来", "岁月", "年少",
        "旧", "曾经"
    ]):
        return "怀旧"

    if any(k in text for k in [
        "敢", "勇敢", "梦想", "加油", "向前", "坚持", "不怕"
    ]):
        return "励志"

    if any(k in text for k in [
        "燃", "战", "英雄", "孤勇者", "热血", "battle"
    ]):
        return "热血"

    if any(k in text for k in [
        "安静", "夜", "月", "温柔", "慢慢", "轻轻"
    ]):
        return "安静"

    if any(k in text for k in [
        "治愈", "暖", "阳光", "陪伴"
    ]):
        return "治愈"

    if model_mood == "其他":
        return "深情"

    return model_mood


def normalize_tag(value, allowed_tags, default_tag):
    value = str(value).strip()

    if value in allowed_tags:
        return value

    return default_tag


def normalize_model_result(item):
    item_id = int(item["item_id"])

    style_tag = normalize_tag(
        item.get("style_tag", ""),
        STYLE_TAGS,
        "其他"
    )

    mood_tag = normalize_tag(
        item.get("mood_tag", ""),
        MOOD_TAGS,
        "其他"
    )

    return {
        "item_id": item_id,
        "style_tag": style_tag,
        "mood_tag": mood_tag
    }


def apply_post_rules(result_df, batch_df):
    song_map = dict(
        zip(
            batch_df["item_id"].astype(int),
            batch_df["song_artist"].astype(str)
        )
    )

    fixed_rows = []

    for _, row in result_df.iterrows():
        item_id = int(row["item_id"])
        song_artist = song_map.get(item_id, "")

        style_tag = str(row["style_tag"])
        mood_tag = str(row["mood_tag"])

        style_tag = infer_style_by_rule(song_artist, style_tag)
        mood_tag = infer_mood_by_rule(song_artist, mood_tag)

        fixed_rows.append({
            "item_id": item_id,
            "song_artist": song_artist,
            "style_tag": style_tag,
            "mood_tag": mood_tag
        })

    fixed_df = pd.DataFrame(fixed_rows)

    return fixed_df


# =========================
# 8. 调用 DeepSeek
# =========================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=20)
)
def tag_song_batch(batch_df):
    user_prompt = build_user_prompt(batch_df)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=5000,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    content = response.choices[0].message.content

    if content is None or content.strip() == "":
        raise ValueError("模型返回内容为空")

    if DEBUG_PRINT_RAW:
        print("\n模型原始返回：")
        print(content[:1000])

    data = extract_json(content)

    if "results" not in data:
        raise ValueError("模型返回 JSON 中缺少 results 字段")

    results = data["results"]

    normalized_results = [
        normalize_model_result(item)
        for item in results
    ]

    result_df = pd.DataFrame(normalized_results)

    input_ids = set(batch_df["item_id"].astype(int).tolist())
    output_ids = set(result_df["item_id"].astype(int).tolist())

    missing_ids = input_ids - output_ids

    if missing_ids:
        raise ValueError(f"模型漏标 item_id：{missing_ids}")

    result_df = result_df[result_df["item_id"].isin(input_ids)].copy()
    result_df = result_df.drop_duplicates(subset=["item_id"], keep="last")

    result_df = apply_post_rules(result_df, batch_df)

    return result_df.to_dict(orient="records")


# =========================
# 9. 读取歌曲映射表
# =========================

if not input_path.exists():
    raise FileNotFoundError(f"找不到输入文件：{input_path}")

songs_df = pd.read_csv(input_path, encoding="utf-8-sig")

required_cols = ["item_id", "song_artist"]

for col in required_cols:
    if col not in songs_df.columns:
        raise ValueError(f"song_id_mapping.csv 缺少字段：{col}")

songs_df = songs_df[required_cols].copy()
songs_df["item_id"] = songs_df["item_id"].astype(int)
songs_df["song_artist"] = songs_df["song_artist"].astype(str).str.strip()

songs_df = songs_df.drop_duplicates(subset=["item_id"])
songs_df = songs_df.sort_values("item_id").reset_index(drop=True)

if TEST_LIMIT is not None:
    songs_df = songs_df.head(TEST_LIMIT).copy()

total_song_count = len(songs_df)

print("总歌曲数量：", total_song_count)


# =========================
# 10. 是否重置输出文件
# =========================

if RESET_OUTPUT_ON_START and output_path.exists():
    output_path.unlink()
    print("已删除旧输出文件，将重新生成：", output_path)


# =========================
# 11. 读取已有结果，自动续跑
# =========================

if output_path.exists():
    existing_df = pd.read_csv(output_path, encoding="utf-8-sig")

    required_output_cols = [
        "item_id",
        "song_artist",
        "style_tag",
        "mood_tag"
    ]

    for col in required_output_cols:
        if col not in existing_df.columns:
            raise ValueError(f"已有输出文件缺少字段：{col}，请检查文件：{output_path}")

    existing_df["item_id"] = existing_df["item_id"].astype(int)

    existing_df = existing_df.drop_duplicates(
        subset=["item_id"],
        keep="last"
    ).sort_values("item_id")

    done_ids = set(existing_df["item_id"].astype(int).tolist())

    print("检测到已有输出文件：", output_path)
    print("已完成数量：", len(done_ids))

else:
    existing_df = pd.DataFrame(columns=[
        "item_id",
        "song_artist",
        "style_tag",
        "mood_tag"
    ])
    done_ids = set()

    print("未检测到已有输出文件，将创建新文件：", output_path)


remain_df = songs_df[~songs_df["item_id"].isin(done_ids)].copy()
remain_df = remain_df.reset_index(drop=True)

print("全量剩余待处理数量：", len(remain_df))


# =========================
# 12. 控制本次运行数量
# =========================

if MAX_SONGS_PER_RUN is not None:
    run_df = remain_df.head(MAX_SONGS_PER_RUN).copy()
else:
    run_df = remain_df.copy()

run_df = run_df.reset_index(drop=True)

print("本次计划处理数量：", len(run_df))

if len(run_df) == 0:
    print("\n没有剩余歌曲需要处理，全部完成！")
    print("最终文件：", output_path)
    raise SystemExit


# =========================
# 13. 批量打标签，只保存一个文件
# =========================

num_batches = math.ceil(len(run_df) / BATCH_SIZE)

for batch_idx in tqdm(range(num_batches), desc="正在用 DeepSeek 生成风格/情绪标签"):
    start = batch_idx * BATCH_SIZE
    end = start + BATCH_SIZE

    batch_df = run_df.iloc[start:end].copy()

    try:
        results = tag_song_batch(batch_df)

        batch_result_df = pd.DataFrame(results)

        existing_df = pd.concat(
            [existing_df, batch_result_df],
            ignore_index=True
        )

        existing_df = existing_df.drop_duplicates(
            subset=["item_id"],
            keep="last"
        ).sort_values("item_id")

        existing_df = existing_df[[
            "item_id",
            "song_artist",
            "style_tag",
            "mood_tag"
        ]]

        # 每批保存一次，所以中途停止也不会丢太多
        existing_df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        finished_count = len(existing_df)
        remain_count = total_song_count - finished_count

        print(
            f"\n已保存。本次进度：{min(end, len(run_df))}/{len(run_df)}，"
            f"总进度：{finished_count}/{total_song_count}，"
            f"剩余：{remain_count}"
        )

        time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n你手动停止了程序。已完成批次已经保存。")
        print("下次直接重新运行即可继续。")
        raise SystemExit

    except Exception as e:
        print(f"\n第 {batch_idx} 批处理失败：{e}")
        print("程序已停止。已完成批次已经保存。")
        print("下次直接重新运行即可从当前文件继续。")
        raise


# =========================
# 14. 输出统计
# =========================

final_df = pd.read_csv(output_path, encoding="utf-8-sig")

print("\n本次运行完成！")
print("当前输出文件：", output_path)
print("当前累计完成数量：", len(final_df))
print("总歌曲数量：", total_song_count)
print("剩余数量：", total_song_count - len(final_df))

print("\n当前风格标签分布：")
print(final_df["style_tag"].value_counts(dropna=False))

print("\n当前情绪标签分布：")
print(final_df["mood_tag"].value_counts(dropna=False))