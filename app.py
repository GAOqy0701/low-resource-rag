import asyncio
if asyncio.get_event_loop_policy().__class__.__name__ == "WindowsProactorEventLoopPolicy":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os
import re
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DB_PATH = "faiss_tourism_db_v4"

tourism_corpus_list = [
    "桂林位于广西壮族自治区东北部，属于亚热带季风气候，雨水充沛，植被茂盛，以喀斯特山水风光闻名，是国内老牌世界旅游城市。桂林漓江是桂林核心景区，起点在桂林市区，终点到阳朔，两岸奇峰、倒影、竹林是标志性景观，最经典游玩方式是乘坐漓江游船。",
    "阳朔隶属于桂林市，地处漓江下游，距离桂林市区大约65公里。阳朔西街是一条百年老街，餐饮、文创、酒吧集中；遇龙河水流平缓，主打人工竹筏漂流，风景清幽。",
    "杭州地处浙江省北部，钱塘江下游，西湖是杭州标志性5A级景区，西湖主景区免费对外开放，环湖可以骑行、散步，四季景色差异明显：春有苏堤春晓，秋有三潭印月。",
    "西湖包含断桥、苏堤、白堤、雷峰塔、三潭印月等多处知名景点。雷峰塔位于西湖南岸，重建之后可以登塔俯瞰整个西湖湖面。",
    "张家界位于湖南省西北部，张家界国家森林公园是我国第一个国家森林公园，以石英砂岩峰林地貌为特色，三千奇峰拔地而起。景区内有天门山、玻璃栈道、金鞭溪等热门点位，适合爬山观景。",
    "凤凰古城在湖南省湘西土家族苗族自治州，沱江穿城而过，古城保留大量苗族、土家族吊脚楼建筑。凤凰古城夜景灯光沿沱江布置，是古城最出圈的景色，适合傍晚拍照。",
    "西安位于陕西省，是十三朝古都，历史底蕴深厚。兵马俑属于秦始皇陵博物院，位于西安临潼区，是世界八大奇迹之一；大雁塔在西安城南，是唐代留存的标志性建筑。",
    "苏州地处江苏省，被称为东方水城，水网密布。苏州园林是代表性景观，拙政园、狮子林、留园都是古典园林，以假山、池水、亭台布局精巧著称。",
    "厦门位于福建省东南沿海，属于海岛城市。鼓浪屿是厦门的知名岛屿景区，岛上禁止机动车通行，遍布欧式老别墅，适合慢慢散步游览。",
]

COVERED_CITIES = {
    "桂林": ["桂林", "漓江", "阳朔", "遇龙河"],
    "阳朔": ["阳朔", "漓江", "遇龙河", "西街", "桂林"],
    "杭州": ["杭州", "西湖", "断桥", "苏堤", "白堤", "雷峰塔", "三潭印月"],
    "西湖": ["杭州", "西湖", "断桥", "苏堤", "白堤", "雷峰塔", "三潭印月"],
    "张家界": ["张家界", "天门山", "玻璃栈道", "金鞭溪", "国家森林公园"],
    "凤凰": ["凤凰", "凤凰古城", "沱江", "吊脚楼"],
    "西安": ["西安", "兵马俑", "大雁塔", "秦始皇陵", "临潼"],
    "苏州": ["苏州", "拙政园", "狮子林", "留园", "园林"],
    "厦门": ["厦门", "鼓浪屿"],
}

OTHER_PLACES = [
    "北京", "上海", "广州", "深圳", "成都", "重庆", "南京", "武汉", "天津", "青岛",
    "大连", "哈尔滨", "长春", "沈阳", "济南", "郑州", "长沙", "南昌", "福州", "昆明",
    "贵阳", "南宁", "海口", "三亚", "拉萨", "兰州", "西宁", "银川", "乌鲁木齐", "呼和浩特",
    "黄山", "泰山", "华山", "峨眉山", "九寨沟", "丽江", "大理", "平遥", "敦煌",
    "故宫", "长城", "颐和园", "天坛", "外滩", "东方明珠", "布达拉宫",
]


@st.cache_resource
def load_embedding():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)


def build_vector_db():
    embed = load_embedding()
    splitter = RecursiveCharacterTextSplitter(chunk_size=160, chunk_overlap=20)
    chunks = []
    for para in tourism_corpus_list:
        chunks.extend(splitter.split_text(para))
    db = FAISS.from_texts(chunks, embed)
    db.save_local(DB_PATH)
    return db


@st.cache_resource
def get_vector_db():
    embed = load_embedding()
    if os.path.exists(DB_PATH):
        return FAISS.load_local(DB_PATH, embed, allow_dangerous_deserialization=True)
    return build_vector_db()


def detect_place(question: str):
    for city, kws in COVERED_CITIES.items():
        if any(k in question for k in kws):
            return city, None
    for place in OTHER_PLACES:
        if place in question:
            return None, place
    return None, None


def retrieve_by_city(db, query, city, top_k=3):
    kws = COVERED_CITIES.get(city, [city])
    docs = db.similarity_search(query, k=top_k * 4)
    kept = [d for d in docs if any(k in d.page_content for k in kws)]
    return kept[:top_k]


def build_answer(context, city):
    if not context.strip() or city is None:
        return None
    kws = COVERED_CITIES.get(city, [city])
    sentences = re.split(r"[。；\n]", context)
    picked = [s.strip() for s in sentences if s.strip() and any(k in s for k in kws)]
    seen, result = set(), []
    for s in picked:
        if s not in seen:
            seen.add(s)
            result.append(s)
    if not result:
        return None
    return "。".join(result[:6]) + "。"


def answer_question(question, db):
    city, uncovered = detect_place(question)

    if uncovered:
        return {
            "status": "miss",
            "city": None,
            "uncovered": uncovered,
            "answer": f"没有查到相关资料：知识库暂未收录「{uncovered}」。",
            "docs": [],
        }

    if city is None:
        return {
            "status": "miss",
            "city": None,
            "uncovered": None,
            "answer": "没有查到相关资料：请在问题中注明具体城市或景点名。",
            "docs": [],
        }

    docs = retrieve_by_city(db, question, city, top_k=3)
    context = "\n".join(d.page_content for d in docs)
    ans = build_answer(context, city)
    if not ans:
        return {
            "status": "miss",
            "city": city,
            "uncovered": None,
            "answer": "没有查到相关资料。",
            "docs": docs,
        }

    return {
        "status": "hit",
        "city": city,
        "uncovered": None,
        "answer": ans,
        "docs": docs,
    }


st.set_page_config(page_title="国内旅游景点问答系统", layout="wide")
st.title("国内旅游景点问答系统")
st.caption("多跳检索 · 知识库问答")

# 轻量自定义样式：圆角卡片、标签、示例按钮
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; max-width: 1100px;}
    .kpi-row {display: flex; gap: 10px; flex-wrap: wrap; margin: 6px 0 4px 0;}
    .kpi-pill {
        background: #f3f6fb; color: #324a6d; border: 1px solid #e2eaf5;
        border-radius: 999px; padding: 3px 10px; font-size: 12px; line-height: 1.6;
    }
    .ans-card {
        background: #f7fbf7; border: 1px solid #d9efd9; border-left: 4px solid #38a169;
        border-radius: 10px; padding: 16px 18px; font-size: 15px; line-height: 1.75;
        color: #1e3a1e;
    }
    .miss-card {
        background: #fff8ec; border: 1px solid #f3dfb8; border-left: 4px solid #d69e2e;
        border-radius: 10px; padding: 16px 18px; font-size: 15px; line-height: 1.75;
        color: #6b4e16;
    }
    .ref-item {
        background: #fafbfc; border: 1px solid #e6e8eb; border-radius: 8px;
        padding: 10px 12px; margin-bottom: 8px; font-size: 13px; color: #444; line-height: 1.65;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

db = get_vector_db()

# 知识库覆盖范围：用一排标签展示，而不是一行平淡 caption
st.markdown("**知识库覆盖城市 / 景区**")
st.markdown(
    '<div class="kpi-row">' + "".join(
        f'<span class="kpi-pill">{c}</span>' for c in COVERED_CITIES.keys()
    ) + "</div>",
    unsafe_allow_html=True,
)

# 示例问题快捷按钮
examples = ["西安有什么景点", "西湖怎么玩", "凤凰古城夜景", "北京有什么景点"]
st.markdown("**试试这些问题**")
cols = st.columns(len(examples))
clicked_example = None
for i, ex in enumerate(examples):
    if cols[i].button(ex, use_container_width=True):
        clicked_example = ex

with st.form("query_form"):
    default_q = clicked_example if clicked_example else "西安有什么景点"
    user_q = st.text_input("请输入旅游相关问题：", value=default_q)
    submitted = st.form_submit_button("开始查询", type="primary")

if (submitted or clicked_example) and user_q.strip():
    with st.spinner("正在检索并组织答案..."):
        res = answer_question(user_q, db)

    st.divider()
    st.subheader("📌 问答结果")

    if res["status"] == "hit":
        st.markdown(
            f'<div class="ans-card">{res["answer"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="kpi-row">'
            f'<span class="kpi-pill">命中实体：{res["city"]}</span>'
            f'<span class="kpi-pill">参考片段：{len(res["docs"])}</span>'
            f'<span class="kpi-pill">状态：已匹配知识库</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="miss-card">{res["answer"]}</div>',
            unsafe_allow_html=True,
        )
        tag = res.get("uncovered") or res.get("city") or "未识别地名"
        st.markdown(
            f'<div class="kpi-row">'
            f'<span class="kpi-pill">识别实体：{tag}</span>'
            f'<span class="kpi-pill">状态：知识库未命中</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # 参考依据默认折叠，需要时再展开
    if res["docs"]:
        with st.expander("查看参考依据（检索到的原文片段）"):
            for d in res["docs"]:
                st.markdown(
                    f'<div class="ref-item">{d.page_content}</div>',
                    unsafe_allow_html=True,
                )

    with st.expander("查看生成给大模型的提示词"):
        context = "\n".join(d.page_content for d in res["docs"])
        prompt = f"""【检索知识库上下文】
{context}
【用户问题】
{user_q}
要求：基于上面给出的资料回答，不要编造信息；资料没有就说明没有查到相关资料。
"""
        st.code(prompt, language="text")