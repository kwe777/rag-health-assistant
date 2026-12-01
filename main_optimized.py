import os
import time
import threading
import socket
import warnings
import base64
import mimetypes
import asyncio
import logging
import json
from datetime import datetime
from collections import defaultdict, OrderedDict
from logging.handlers import RotatingFileHandler
import gradio as gr
from dotenv import load_dotenv
from langchain_core._api.deprecation import LangChainDeprecationWarning
warnings.filterwarnings("ignore", message="`langchain-community` is being sunset.*")
warnings.filterwarnings("ignore", message="The class `Chroma` was deprecated.*")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*")
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)
from langchain_core.prompts import PromptTemplate
from langchain_community.chat_models import ChatTongyi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
import jieba
from dashscope import TextReRank, MultiModalConversation
import dashscope

load_dotenv()
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
if DASHSCOPE_API_KEY:
    os.environ["DASHSCOPE_API_KEY"] = DASHSCOPE_API_KEY
else:
    print("警告：未设置 DASHSCOPE_API_KEY，调用通义千问/DashScope 时会失败。请参考 .env.example 配置。")

# ========== 日志配置 ==========
logger = logging.getLogger("health_rag_app")
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = RotatingFileHandler("app.log", maxBytes=1 * 1024 * 1024, backupCount=5, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

# ========== 大模型懒加载 ==========
llm = None
def has_dashscope_key():
    return bool(os.getenv("DASHSCOPE_API_KEY", "").strip())

def get_llm():
    global llm
    if not has_dashscope_key():
        return None
    if llm is None:
        llm = ChatTongyi(model="qwen-max", temperature=0.3)
    return llm

# ========== 全局变量 ==========
db = None
bm25_index = None
bm25_docs = []
bm25_sources = []
answer_cache = OrderedDict()
MAX_CACHE_SIZE = 200
rate_limit = defaultdict(list)
RATE_LIMIT = 15
RATE_WINDOW = 60
MAX_INPUT_LENGTH = 800

# ========== 免责声明 ==========
DISCLAIMER = "\n\n> ⚕️ **温馨提示**：以上内容仅用于健康养生科普，不能替代专业医生诊断；如症状持续、加重或出现急性不适，请及时就医。"

# ========== 实体扩展词典 ==========
ENTITY_EXPANSION = {
    "头痛": "风寒头痛 肝阳头痛 血虚头痛 痰浊头痛 偏头痛",
    "失眠": "心肾不交失眠 肝火扰心失眠 心脾两虚失眠 阴虚失眠",
    "咳嗽": "风寒咳嗽 风热咳嗽 痰湿咳嗽 阴虚咳嗽 燥咳",
    "便秘": "热秘 气秘 虚秘 冷秘 气虚便秘",
    "腹痛": "胃寒腹痛 食积腹痛 气滞腹痛 虚寒腹痛",
    "月经不调": "肝郁月经不调 血虚月经不调 肾虚月经不调 血瘀",
    "腰痛": "寒湿腰痛 肾虚腰痛 血瘀腰痛 湿热腰痛",
    "头晕": "气血亏虚头晕 肝阳上亢头晕 痰湿中阻头晕 肾精不足",
    "胃痛": "寒邪犯胃 食滞胃痛 肝气犯胃 脾胃虚寒 胃阴不足",
    "乏力": "气虚乏力 湿困乏力 阳虚乏力 气血不足",
    "舌苔": "舌质 舌色 舌苔厚薄 齿痕 裂纹 舌象 舌诊",
    "祛湿": "湿气 痰湿 脾虚 运化 饮食调理 健脾利湿",
    "上火": "肝火 心火 胃火 肺火 阴虚火旺 清热降火",
    "脾虚": "脾胃虚弱 脾失健运 消化不良 食欲不振 健脾养胃",
    "肾虚": "肾阴虚 肾阳虚 肾精不足 腰膝酸软 补肾",
}

# ========== 健康关键词 ==========
HEALTH_KEYWORDS = [
    "痛", "酸", "胀", "咳", "眠", "睡", "胃", "脾", "肝", "肾", "湿", "火", "寒", "热",
    "舌", "苔", "便秘", "腹泻", "乏力", "头晕", "月经", "养生", "调理", "饮食", "运动",
    "穴位", "经络", "气血", "阴阳", "体质", "祛湿", "上火", "脾虚", "肾虚", "养颜",
    "减肥", "瘦身", "排毒", "补气", "养血", "安神", "健脾", "养胃", "润肺", "清肝",
]

# ========== 危险信号关键词 ==========
RED_FLAG_KEYWORDS = [
    "胸痛", "呼吸困难", "昏迷", "抽搐", "大出血", "剧烈头痛", "偏瘫", "高烧不退",
    "黑便", "咯血", "吐血", "意识模糊", "休克", "严重外伤",
]

# ========== 默认收集信息 ==========
DEFAULT_COLLECTED_INFO = {
    "symptom": None,
    "duration": None,
    "accompany": None,
    "habits": None,
    "gender": None,
    "age": None,
}

# ========== 常见问题推荐 ==========
COMMON_QUESTIONS = [
    "经常失眠多梦怎么调理？",
    "脾胃虚弱吃什么食物好？",
    "体内湿气重怎么祛除？",
    "肝火旺盛有什么表现？",
    "气血不足如何食补？",
    "季节性养生注意事项？",
    "久坐上班族如何养生？",
    "便秘怎么通过饮食调理？",
]

# ========== 每日养生小贴士 ==========
DAILY_TIPS = [
    {
        "title": "晨起养生三件事",
        "content": "早起一杯温水唤醒脾胃，揉腹36圈促肠道蠕动，伸懒腰舒展全身经络。"
    },
    {
        "title": "午间养心法",
        "content": "午时小憩15-30分钟养心安神，饭后慢走百步助消化，避免立即午睡。"
    },
    {
        "title": "睡前调养秘方",
        "content": "睡前温水泡脚15分钟，按揉涌泉穴，远离手机静心养神。"
    },
    {
        "title": "饮食养生原则",
        "content": "早吃好午吃饱晚吃少，细嚼慢咽七分饱，顺应时节吃当地食材。"
    },
    {
        "title": "春季养肝要点",
        "content": "早睡早起疏肝气，多吃绿色蔬菜，保持心情舒畅少生气。"
    },
    {
        "title": "夏季养心清热",
        "content": "清热祛湿多吃苦味食物，适当出汗排毒，避免过度贪凉伤阳气。"
    },
    {
        "title": "秋季润肺防燥",
        "content": "滋阴润燥多吃白色食物，早睡早起收神气，适当运动增免疫。"
    },
    {
        "title": "冬季补肾藏精",
        "content": "温补养肾多吃黑色食物，早睡晚起待日光，减少消耗藏精气。"
    },
]

# ========== 节气养生（简化版） ==========
SOLAR_TERMS = {
    "spring": ["立春", "雨水", "惊蛰", "春分", "清明", "谷雨"],
    "summer": ["立夏", "小满", "芒种", "夏至", "小暑", "大暑"],
    "autumn": ["立秋", "处暑", "白露", "秋分", "寒露", "霜降"],
    "winter": ["立冬", "小雪", "大雪", "冬至", "小寒", "大寒"],
}

SEASON_TIPS = {
    "spring": "春季养生重在养肝，宜早睡早起，多吃绿色蔬菜，保持心情舒畅。",
    "summer": "夏季养生重在养心，宜清热祛湿，多吃苦味食物，避免过度贪凉。",
    "autumn": "秋季养生重在养肺，宜滋阴润燥，多吃白色食物，注意防寒保暖。",
    "winter": "冬季养生重在养肾，宜温补藏精，多吃黑色食物，早睡晚起待日光。",
}


# ===================== 向量库相关 =====================
def create_chroma_from_documents(documents, embeddings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainDeprecationWarning)
        return Chroma.from_documents(documents, embeddings, persist_directory="./chroma_db")

def load_chroma_store(embeddings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainDeprecationWarning)
        return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

def sanitize_for_log(text, limit=120):
    text = (text or "").replace("\n", " ").replace("\r", " ").strip()
    api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if api_key:
        text = text.replace(api_key, "[API_KEY]")
    return text[:limit]

# ========== 缓存 ==========
def get_cache(cache_key):
    if cache_key in answer_cache:
        answer_cache.move_to_end(cache_key)
        return answer_cache[cache_key]
    return None

def set_cache(cache_key, answer):
    if len(answer_cache) >= MAX_CACHE_SIZE:
        answer_cache.popitem(last=False)
    answer_cache[cache_key] = answer

# ========== 限流 ==========
def is_rate_limited(client_id):
    now = time.time()
    requests = rate_limit[client_id]
    while requests and requests[0] < now - RATE_WINDOW:
        requests.pop(0)
    if len(requests) >= RATE_LIMIT:
        return True
    requests.append(now)
    return False

# ========== 查询扩展 ==========
def expand_query(user_input):
    expansions = []
    for symptom, mapping in ENTITY_EXPANSION.items():
        if symptom in user_input:
            expansions.append(mapping)
    return user_input + " " + " ".join(expansions) if expansions else user_input

def is_health_query(text):
    return any(keyword in (text or "") for keyword in HEALTH_KEYWORDS)

def has_red_flag(text):
    return any(keyword in (text or "") for keyword in RED_FLAG_KEYWORDS)

# ========== 会话管理 ==========
def create_session(sessions=None, name_prefix="对话"):
    sessions = sessions or {}
    new_id = max(sessions.keys(), default=0) + 1
    welcome_msg = [
        {"role": "assistant", "content": "👋 您好！我是**润生堂**的AI养生顾问。\n\n我可以帮您：\n- 🍵 **健康咨询**：解答各类养生调理问题\n- 📷 **舌象分析**：上传舌象图片获得调理建议\n- 📚 **知识库问答**：基于您上传的资料精准回答\n- 📋 **个性化建议**：填写健康档案获得更精准的建议\n\n您可以直接提问，或点击右侧「常见问题」快速开始～"}
    ]
    sessions[new_id] = {
        "name": f"{name_prefix}{new_id}",
        "history": welcome_msg,
        "first_question": None,
        "dialog_state": "idle",
        "collected_info": DEFAULT_COLLECTED_INFO.copy(),
        "ask_step": 0,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "message_count": 1,
    }
    return sessions, new_id

def get_session_display_name(session):
    first_question = (session.get("first_question") or "").strip()
    if first_question:
        summary = first_question[:15] + "..." if len(first_question) > 15 else first_question
        return f"{summary}"
    return session.get("name", "新对话")

def session_choices(sessions):
    return [(get_session_display_name(sessions[key]), key) for key in sorted(sessions, reverse=True)]

def profile_to_text(user_profile):
    if not user_profile:
        return ""
    parts = []
    age = str(user_profile.get("age") or "").strip()
    gender = str(user_profile.get("gender") or "").strip()
    health = str(user_profile.get("health") or "").strip()
    if age:
        parts.append(f"年龄：{age}岁")
    if gender and gender != "保密":
        parts.append(f"性别：{gender}")
    if health:
        parts.append(f"健康关注点：{health}")
    return "；".join(parts)

def get_current_season():
    month = datetime.now().month
    if 3 <= month <= 5:
        return "spring"
    elif 6 <= month <= 8:
        return "summer"
    elif 9 <= month <= 11:
        return "autumn"
    else:
        return "winter"

# ===================== 知识库构建 =====================
def build_knowledge_base(files):
    global db, bm25_index, bm25_docs, bm25_sources
    if not has_dashscope_key():
        return "⚠️ 请先在 .env 中配置 DASHSCOPE_API_KEY，再构建知识库。"
    if not files:
        return "📁 请先上传文件！"
    
    documents = []
    file_count = 0
    for file_path in files:
        try:
            filename = os.path.basename(file_path)
            if file_path.endswith(".pdf"):
                docs = PyPDFLoader(file_path).load()
            elif file_path.endswith(".docx"):
                docs = Docx2txtLoader(file_path).load()
            elif file_path.endswith(".txt") or file_path.endswith(".md"):
                docs = TextLoader(file_path, encoding="utf-8").load()
            else:
                continue
            
            for doc in docs:
                doc.metadata["source"] = filename
            documents.extend(docs)
            file_count += 1
        except Exception as e:
            error_msg = f"加载文件失败：{file_path}，错误详情：{str(e)}"
            print(error_msg)
            return f"❌ 加载失败：{error_msg}"
    
    if not documents:
        return "⚠️ 未找到可处理的文档，请上传 PDF、Word 或 TXT 文件。"
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "，", " "]
    )
    texts = text_splitter.split_documents(documents)
    embeddings = DashScopeEmbeddings(model="text-embedding-v2")
    
    if db is not None:
        db.add_documents(texts)
        new_texts = [t.page_content for t in texts]
        new_sources = [t.metadata.get("source", "未知") for t in texts]
        bm25_docs.extend(new_texts)
        bm25_sources.extend(new_sources)
        tokenized_docs = [list(jieba.cut(doc)) for doc in bm25_docs]
        bm25_index = BM25Okapi(tokenized_docs)
        result_msg = f"✅ 已追加 {len(texts)} 个知识片段，来自 {file_count} 个文件"
    else:
        db = create_chroma_from_documents(texts, embeddings)
        bm25_docs = [t.page_content for t in texts]
        bm25_sources = [t.metadata.get("source", "未知") for t in texts]
        tokenized_docs = [list(jieba.cut(doc)) for doc in bm25_docs]
        bm25_index = BM25Okapi(tokenized_docs)
        result_msg = f"✅ 知识库构建完成！共 {len(texts)} 个知识片段，来自 {file_count} 个文件"
    
    print(result_msg)
    return result_msg

# ===================== 混合检索 =====================
def hybrid_search(query, db, bm25_index, bm25_docs, top_k=12):
    vector_results = db.similarity_search_with_score(query, k=top_k)
    
    tokenized_query = list(jieba.cut(query))
    bm25_scores = bm25_index.get_scores(tokenized_query)
    
    if len(bm25_scores) == 0:
        results = []
        for doc, score in vector_results[:top_k]:
            results.append({
                "doc": doc,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "知识库"),
                "score": 1.0 / (1.0 + score)
            })
        return results
    
    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
    
    doc_map = {}
    for doc, score in vector_results:
        content = doc.page_content
        vec_sim = 1.0 / (1.0 + score)
        doc_map[content] = {
            'doc': doc,
            'content': content,
            'source': doc.metadata.get("source", "知识库"),
            'vector_score': vec_sim,
            'bm25_score': 0.0
        }
    
    max_bm25 = bm25_scores.max() if bm25_scores.max() > 0 else 1.0
    for idx in top_bm25_indices:
        content = bm25_docs[idx]
        source = bm25_sources[idx] if idx < len(bm25_sources) else "知识库"
        bm25_norm = bm25_scores[idx] / max_bm25
        if content in doc_map:
            doc_map[content]['bm25_score'] = bm25_norm
        else:
            fake_doc = Document(page_content=content, metadata={"source": source})
            doc_map[content] = {
                'doc': fake_doc,
                'content': content,
                'source': source,
                'vector_score': 0.0,
                'bm25_score': bm25_norm
            }
    
    results = []
    for content, scores in doc_map.items():
        final_score = 0.55 * scores['vector_score'] + 0.45 * scores['bm25_score']
        scores['final_score'] = final_score
        results.append(scores)
    
    results.sort(key=lambda x: x['final_score'], reverse=True)
    return results[:top_k]

# ===================== 重排序 =====================
def rerank(query, docs, top_k=5):
    if not docs:
        return []
    documents = [d['content'] if isinstance(d, dict) else d.page_content for d in docs]
    try:
        resp = TextReRank.call(
            model='gte-rerank',
            query=query,
            documents=documents,
            top_n=top_k
        )
        if resp.status_code == 200:
            reranked_indices = [item['index'] for item in resp.output['results']]
            return [docs[i] for i in reranked_indices]
        logger.warning(f"重排序不可用，已降级为原始检索排序：{getattr(resp, 'message', 'unknown error')}")
    except Exception as exc:
        logger.warning(f"重排序异常，已降级为原始检索排序：{exc}")
    return docs[:top_k]

# ===================== BM25 重建 =====================
def rebuild_bm25_from_db():
    global bm25_index, bm25_docs, bm25_sources
    if db is None:
        return
    try:
        all_data = db.get(include=["documents", "metadatas"])
        existing_docs = all_data.get("documents", [])
        existing_metas = all_data.get("metadatas", [])
        if not existing_docs:
            print("知识库中暂无文档")
            return
        tokenized_docs = [list(jieba.cut(doc)) for doc in existing_docs]
        bm25_docs = existing_docs
        bm25_sources = [m.get("source", "知识库") if m else "知识库" for m in existing_metas]
        bm25_index = BM25Okapi(tokenized_docs)
        print(f"BM25 索引构建完成，共 {len(bm25_docs)} 个文档")
    except Exception as exc:
        bm25_docs = []
        bm25_sources = []
        bm25_index = None
        print(f"BM25 索引后台构建失败：{exc}")

def schedule_bm25_rebuild(delay_seconds=30):
    def worker():
        time.sleep(delay_seconds)
        rebuild_bm25_from_db()
    threading.Thread(target=worker, daemon=True).start()

# ===================== 端口检测 =====================
def is_port_available(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True

def get_launch_port(default_port=7860, search_count=80):
    env_port = os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        try:
            requested_port = int(env_port)
        except ValueError:
            print(f"GRADIO_SERVER_PORT={env_port} 不是有效端口，将自动寻找可用端口")
        else:
            if is_port_available(requested_port):
                return requested_port
            print(f"端口 {requested_port} 已被占用，将自动寻找可用端口")
    for port in range(default_port, default_port + search_count):
        if is_port_available(port):
            if port != default_port:
                print(f"端口 {default_port} 已被占用，已切换到 {port}")
            return port
    raise OSError(f"未找到可用端口，请释放 {default_port}-{default_port + search_count - 1} 范围内的端口")

# ===================== 多模态图像分析 =====================
def normalize_image_path(image):
    if not image:
        return None
    if isinstance(image, str):
        return image
    if isinstance(image, dict):
        return image.get("path") or image.get("name")
    return getattr(image, "name", None) or str(image)

def analyze_image(image) -> str:
    if not has_dashscope_key():
        return "图片分析失败：请先在 .env 中配置 DASHSCOPE_API_KEY。"
    image_path = normalize_image_path(image)
    if not image_path or not os.path.exists(image_path):
        return ""
    try:
        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()
        mime_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
        messages = [{
            "role": "user",
            "content": [
                {"image": f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('utf-8')}"},
                {"text": "请用中文详细描述这张图片的内容，重点关注与健康、养生相关的特征。例如舌苔颜色、厚薄、裂纹、齿痕、舌质，或食材名称、新鲜度、烹饪状态等。分点描述，不要做医学诊断。"}
            ]
        }]
        response = MultiModalConversation.call(model="qwen-vl-plus", messages=messages)
        if response.status_code == 200:
            return response.output.choices[0].message.content[0]["text"]
        return f"图片分析失败：多模态API返回状态码 {response.status_code}，消息：{response.message}"
    except Exception as exc:
        return f"图片分析异常：{exc}"

def is_image_analysis_error(result: str) -> bool:
    if not result:
        return True
    return result.startswith(("图片分析失败：", "图片分析异常：", "图片处理异常："))

def build_image_augmented_query(message: str, image_desc: str) -> str:
    base_message = (message or "请根据我上传的图片提供健康养生相关分析和建议。").strip()
    
    if any(keyword in image_desc for keyword in ("舌", "舌象", "舌苔", "苔", "齿痕", "裂纹", "舌质")):
        return (
            f"{base_message}\n\n"
            f"【图片观察结果】\n用户上传了一张舌象相关图片，图像识别结果如下：\n{image_desc}\n\n"
            "请根据这张图片反映出的舌象特征，结合中医养生知识进行科普分析，并给出日常调理建议。"
        )
    return (
        f"{base_message}\n\n"
        f"【图片观察结果】\n用户上传了一张健康养生相关图片，图像识别结果如下：\n{image_desc}\n\n"
        "请结合图片内容进行分析，并给出可执行的养生建议。"
    )

# ===================== 流式输出 =====================
async def _stream_answer(chat_history, answer, sessions, current_id):
    chat_history[-1]["content"] = ""
    chunk_size = 4 if len(answer) < 900 else 10
    delay = 0.01 if len(answer) < 900 else 0.003
    for index in range(0, len(answer), chunk_size):
        chat_history[-1]["content"] = answer[:index + chunk_size]
        sessions[current_id]["history"] = chat_history
        yield (
            "",
            chat_history,
            sessions,
            gr.update(choices=session_choices(sessions), value=current_id),
            current_session_label(sessions, current_id),
            get_session_stats(sessions, current_id),
        )
        await asyncio.sleep(delay)

# ===================== 文档检索 =====================
def retrieve_docs(query):
    if db is None:
        return []
    if bm25_index is None or not bm25_docs:
        raw_results = db.similarity_search(query, k=12)
        results = []
        for doc in raw_results:
            results.append({
                "doc": doc,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "知识库"),
                "score": 0.8
            })
    else:
        results = hybrid_search(query, db, bm25_index, bm25_docs, top_k=12)
    
    return rerank(query, results, top_k=5)

# ===================== LLM 调用 =====================
async def call_llm(prompt):
    model = get_llm()
    if model is None:
        return "请先在 .env 中配置 DASHSCOPE_API_KEY，再使用智能问答功能。"
    response = await asyncio.to_thread(lambda: model.invoke([HumanMessage(content=prompt)]))
    return response.content

# ===================== 会话统计 =====================
def get_session_stats(sessions, current_id):
    session = sessions.get(current_id, {})
    history = session.get("history", [])
    user_msgs = sum(1 for m in history if m.get("role") == "user")
    bot_msgs = sum(1 for m in history if m.get("role") == "assistant")
    created = session.get("created_at", "刚刚")
    
    return f"""
**📊 对话统计**
- 提问次数：{user_msgs} 次
- 回答次数：{bot_msgs} 次
- 创建时间：{created}
"""

# ===================== 导出对话 =====================
def export_chat(sessions, current_id):
    session = sessions.get(current_id, {})
    history = session.get("history", [])
    if not history:
        return "⚠️ 暂无对话内容可导出"
    
    md_content = f"""# 🌿 润生堂 - 健康养生对话记录

**导出时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**对话主题**：{get_session_display_name(session)}

---

"""
    for msg in history:
        if msg.get("role") == "user":
            md_content += f"## 👤 用户提问\n\n{msg['content']}\n\n"
        else:
            md_content += f"## 🌿 养生顾问\n\n{msg['content']}\n\n---\n\n"
    
    md_content += "\n> ⚕️ **免责声明**：本对话内容仅供健康养生科普参考，不能替代专业医生诊断。如有身体不适，请及时就医。\n"
    
    filename = f"养生对话_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(md_content)
        return f"✅ 对话已成功导出为：`{filename}`\n\n保存在程序运行目录下。"
    except Exception as e:
        return f"❌ 导出失败：{str(e)}"

# ===================== 当前会话标签 =====================
def current_session_label(sessions, current_id):
    session = sessions.get(current_id, {})
    return f"💬 {get_session_display_name(session)}"

# ===================== 核心聊天函数 =====================
async def respond(
    message,
    chat_history,
    sessions,
    current_id,
    user_profile,
    image=None,
    request: gr.Request = None,
):
    global db, bm25_index, bm25_docs
    sessions = sessions or {}
    if not sessions:
        sessions, current_id = create_session({})
    current_id = int(current_id or min(sessions.keys()))
    
    if current_id not in sessions:
        sessions, current_id = create_session(sessions)
    
    session = sessions[current_id]
    chat_history = list(session.get("history") or chat_history or [])
    message = (message or "").strip()
    image_path = normalize_image_path(image)
    client_id = request.client.host if request and request.client else "local"
    
    if not message and not image_path:
        yield "", chat_history, sessions, gr.update(), current_session_label(sessions, current_id), get_session_stats(sessions, current_id)
        return
    
    if not message and image_path:
        message = "请根据我上传的图片提供健康养生相关分析和建议。"
    
    if len(message) > MAX_INPUT_LENGTH:
        display_message = message[:MAX_INPUT_LENGTH] + "..."
        answer = f"问题过长，请控制在 {MAX_INPUT_LENGTH} 字以内。"
        chat_history.append({"role": "user", "content": display_message})
        chat_history.append({"role": "assistant", "content": answer})
        session["history"] = chat_history
        session["message_count"] = session.get("message_count", 0) + 1
        logger.warning(f"输入过长 | IP:{client_id} | 会话:{current_id} | 长度:{len(message)}")
        yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id), get_session_stats(sessions, current_id)
        return
    
    if is_rate_limited(client_id):
        answer = "请求过于频繁，请稍后再试。"
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})
        session["history"] = chat_history
        session["message_count"] = session.get("message_count", 0) + 1
        logger.warning(f"频率限制触发 | IP:{client_id} | 会话:{current_id}")
        yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id), get_session_stats(sessions, current_id)
        return
    
    if not session.get("first_question"):
        session["first_question"] = message
        session["name"] = f"对话{current_id}"
    
    profile_text = profile_to_text(user_profile)
    display_message = message if not image_path else f"{message}\n\n📷 [已上传图片，正在进行图像观察]"
    
    prior_history = chat_history[-6:]
    
    if not image_path:
        cache_key = f"text::{message}::profile::{profile_text}"
        cached = get_cache(cache_key)
        if cached:
            chat_history.append({"role": "user", "content": message})
            chat_history.append({"role": "assistant", "content": cached})
            session["history"] = chat_history
            session["message_count"] = session.get("message_count", 0) + 1
            logger.info(f"缓存命中 | IP:{client_id} | 会话:{current_id} | 问题:{sanitize_for_log(message)}")
            yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id), get_session_stats(sessions, current_id)
            return
    
    if db is None and not image_path:
        answer = "📚 请先上传并构建知识库，或上传图片进行图像分析。"
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})
        session["history"] = chat_history
        session["message_count"] = session.get("message_count", 0) + 1
        logger.info(f"知识库未就绪 | IP:{client_id} | 会话:{current_id} | 问题:{sanitize_for_log(message)}")
        yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id), get_session_stats(sessions, current_id)
        return
    
    chat_history.append({"role": "user", "content": display_message})
    
    status = "🔍 正在检索健康资料并分析..." if not image_path else "📷 正在分析图片并检索健康资料..."
    if db is None and image_path:
        status = "📷 正在分析图片..."
    
    chat_history.append({"role": "assistant", "content": status})
    session["history"] = chat_history
    yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id), get_session_stats(sessions, current_id)
    
    try:
        image_desc = ""
        image_hint = "本轮未上传图片。"
        final_query = message
        
        if image_path:
            logger.info(f"开始图片分析 | IP:{client_id} | 会话:{current_id}")
            image_desc = await asyncio.to_thread(analyze_image, image_path)
            if image_desc and not is_image_analysis_error(image_desc):
                image_hint = (
                    "用户上传了图片。你看到的是图像识别后的内容，回答时使用“根据你上传的图片观察”或“从图片来看”。"
                    "图片识别结果仅作健康养生科普参考，不可替代医生诊断。"
                )
                final_query = build_image_augmented_query(message, image_desc)
            else:
                final_query = f"{message}\n\n图片识别未成功：{image_desc or '未获得有效图片描述'}"
                logger.warning(f"图片分析未成功 | IP:{client_id} | 会话:{current_id} | {sanitize_for_log(image_desc)}")
        
        expanded_query = expand_query(final_query)
        top_docs = await asyncio.to_thread(retrieve_docs, expanded_query)
        
        # 构建引用来源
        references = []
        if top_docs:
            for i, doc_info in enumerate(top_docs[:3], 1):
                source = doc_info.get("source", "知识库")
                content_preview = doc_info.get("content", "")[:80] + "..."
                references.append(f"{i}. 《{source}》：{content_preview}")
        
        context = "\n\n---\n\n".join([doc_info['content'] for doc_info in top_docs]) if top_docs else "暂无相关知识库资料。"
        
        history_text = ""
        for turn in prior_history:
            speaker = "用户" if turn["role"] == "user" else "助手"
            history_text += f"{speaker}：{turn['content']}\n"
        
        red_flag_rule = (
            "用户描述包含可能需要及时就医的危险信号。回答开头先用醒目的方式提示尽快就医或寻求专业医生帮助，再给一般性养生注意事项。"
            if has_red_flag(final_query)
            else "如果用户描述出现胸痛、呼吸困难、昏迷、抽搐、大出血、偏瘫、高烧不退等危险信号，应优先建议就医。"
        )
        
        season = get_current_season()
        season_tip = SEASON_TIPS.get(season, "")
        
        full_prompt = f"""你是一位专业、温和、严谨的中医健康养生科普顾问。请根据【参考资料】和【用户背景】回答问题。

## 回答原则
1. 以健康科普和日常养生建议为边界，不做确定性医学诊断，不承诺疗效，始终保持专业谨慎的态度。
2. 如果问题过于模糊，先礼貌追问具体方向，如症状持续时间、伴随症状、饮食作息习惯等。
3. 优先结合用户画像，年龄、性别、健康状况会影响建议的针对性和措辞。
4. 严格基于参考资料综合回答；资料没有覆盖时如实说明，可给出一般性养生建议。
5. 如果用户上传了图片，请结合图片识别结果，不要说成是用户自己文字描述的。
6. {red_flag_rule}

## 回答结构要求
请按照以下结构组织回答，使用 Markdown 格式，让内容清晰易读：

### 🔍 症状分析
简要分析可能的原因和相关因素，结合中医理论。

### 🌿 日常调理建议
分点列出具体可执行的调理建议，涵盖：
- **饮食调养**：具体食物推荐和禁忌
- **生活作息**：作息规律和注意事项
- **运动保健**：适合的运动方式
- **穴位按摩**（如适用）：具体穴位和按摩方法

### ⚠️ 需要注意
列出需要警惕的情况和就医建议。

## 时令养生参考
当前季节养生要点：{season_tip}

【用户背景】
{profile_text or "用户未填写画像。"}

【历史对话】
{history_text or "暂无历史对话。"}

【图片处理提示】
{image_hint}

【参考资料】
{context}

【用户当前问题】
{final_query}

养生顾问："""
        
        answer = await call_llm(full_prompt)
        
        # 添加引用来源
        if references and is_health_query(final_query):
            answer += "\n\n---\n\n### 📚 参考来源\n" + "\n".join(references)
        
        # 添加免责声明
        if (is_health_query(final_query) or image_path) and "温馨提示" not in answer:
            answer += DISCLAIMER
        
        if not image_path:
            set_cache(f"text::{message}::profile::{profile_text}", answer)
        
        log_docs = " | ".join([sanitize_for_log(doc_info.get('content', ''), 50) for doc_info in top_docs[:3]]) if top_docs else "无"
        logger.info(
            f"回答完成 | IP:{client_id} | 会话:{current_id} | 查询:{sanitize_for_log(final_query)} | "
            f"检索片段:{log_docs}"
        )
    except Exception as exc:
        logger.exception(f"回答失败 | IP:{client_id} | 会话:{current_id} | 问题:{sanitize_for_log(message)}")
        answer = f"😔 暂时无法完成回复：{exc}"
    
    session["message_count"] = session.get("message_count", 0) + 1
    async for payload in _stream_answer(chat_history, answer, sessions, current_id):
        yield payload


# ===================== 样式定义 =====================
APP_HEAD = """
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  html { background: #faf8f5; }
</style>
"""

APP_CSS = r"""
:root {
  --bg-primary: #faf8f5;
  --bg-secondary: #f5f1ea;
  --bg-card: #ffffff;
  --bg-card-hover: #fdfcfa;
  
  --accent-green: #5a8f6a;
  --accent-green-light: #7ab88a;
  --accent-green-dark: #4a7a5a;
  --accent-green-soft: #e8f2eb;
  
  --accent-gold: #c9a962;
  --accent-gold-light: #e0c98f;
  --accent-gold-soft: #faf5e8;
  
  --accent-teal: #5a9e9f;
  --accent-teal-soft: #e6f2f2;
  
  --text-primary: #2d3a2e;
  --text-secondary: #5a6b5c;
  --text-muted: #8a9a8c;
  
  --border-light: #e8e4dc;
  --border-medium: #d9d4ca;
  
  --shadow-soft: 0 2px 12px rgba(90, 143, 106, 0.08);
  --shadow-medium: 0 4px 24px rgba(90, 143, 106, 0.12);
  --shadow-hover: 0 8px 32px rgba(90, 143, 106, 0.16);
  
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --radius-xl: 20px;
}

* {
  box-sizing: border-box;
  scrollbar-width: thin;
  scrollbar-color: #b8d4be transparent;
}

*::-webkit-scrollbar {
  width: 6px;
  height: 6px;
}

*::-webkit-scrollbar-track {
  background: transparent;
}

*::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, #a8cfb0, #8fbf9a);
  border-radius: 999px;
}

body, .gradio-container {
  min-height: 100vh !important;
  color: var(--text-primary) !important;
  font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans SC", "Segoe UI", sans-serif !important;
  background: 
    radial-gradient(ellipse at top left, rgba(138, 184, 154, 0.12), transparent 50%),
    radial-gradient(ellipse at bottom right, rgba(201, 169, 98, 0.08), transparent 50%),
    var(--bg-primary) !important;
}

.gradio-container {
  max-width: none !important;
  padding: 0 !important;
}

footer {
  display: none !important;
}

#app-shell {
  width: min(1440px, calc(100vw - 32px));
  min-height: calc(100vh - 24px);
  margin: 12px auto !important;
  gap: 16px !important;
  align-items: stretch !important;
}

#left-rail, #chat-panel, #right-panel {
  border: 1px solid var(--border-light) !important;
  background: var(--bg-card) !important;
  box-shadow: var(--shadow-soft);
  border-radius: var(--radius-xl) !important;
  position: relative;
  overflow: hidden;
}

#left-rail {
  padding: 16px !important;
  min-width: 240px !important;
  max-width: 260px !important;
  height: calc(100vh - 24px);
  position: sticky !important;
  top: 12px;
}

#chat-panel {
  min-width: 480px !important;
  padding: 20px !important;
}

#right-panel {
  padding: 16px !important;
  min-width: 280px !important;
  max-width: 320px !important;
  height: calc(100vh - 24px);
  position: sticky !important;
  top: 12px;
}

/* ========== 品牌区 ========== */
.brand-section {
  margin-bottom: 20px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border-light);
}

.brand-lockup {
  display: flex;
  align-items: center;
  gap: 12px;
}

.brand-logo {
  width: 44px;
  height: 44px;
  border-radius: 14px;
  background: linear-gradient(135deg, #7ab88a 0%, #5a8f6a 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 20px;
  box-shadow: 0 4px 12px rgba(90, 143, 106, 0.3);
}

.brand-text strong {
  display: block;
  font-size: 17px;
  color: var(--text-primary);
  font-weight: 700;
}

.brand-text small {
  color: var(--text-muted);
  font-size: 12px;
}

/* ========== 导航 ========== */
.nav-section {
  margin-bottom: 18px;
}

.nav-title {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.1em;
  margin-bottom: 10px;
  padding-left: 4px;
}

.nav-item {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 12px;
  border-radius: var(--radius-md);
  cursor: pointer;
  transition: all 0.2s ease;
  color: var(--text-secondary);
  font-size: 14px;
  margin-bottom: 4px;
}

.nav-item:hover {
  background: var(--accent-green-soft);
  color: var(--accent-green-dark);
}

.nav-item.active {
  background: linear-gradient(135deg, rgba(122, 184, 138, 0.15), rgba(90, 143, 106, 0.1));
  color: var(--accent-green-dark);
  font-weight: 500;
}

.nav-icon {
  width: 22px;
  height: 22px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
}

/* ========== 卡片通用样式 ========== */
.side-card {
  background: var(--bg-secondary);
  border-radius: var(--radius-lg);
  padding: 14px;
  margin-bottom: 14px;
  border: 1px solid var(--border-light);
}

.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.card-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.card-badge {
  font-size: 10px;
  padding: 3px 8px;
  border-radius: 999px;
  background: var(--accent-green-soft);
  color: var(--accent-green-dark);
  font-weight: 600;
}

/* ========== 会话管理 ========== */
#session-dropdown, #session-dropdown * {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-light) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text-primary) !important;
}

.session-display {
  padding: 10px 12px;
  background: var(--bg-card);
  border-radius: var(--radius-md);
  font-size: 13px;
  color: var(--text-secondary);
  border: 1px solid var(--border-light);
  margin-bottom: 10px;
}

/* ========== 文件上传 ========== */
#file-upload, #file-upload * {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

#file-upload .wrap,
#file-upload [class*="dropzone"],
#file-upload [class*="upload"] {
  border: 2px dashed var(--border-medium) !important;
  border-radius: var(--radius-lg) !important;
  background: var(--bg-secondary) !important;
  min-height: 100px !important;
  transition: all 0.2s ease;
}

#file-upload [class*="dropzone"]:hover {
  border-color: var(--accent-green-light) !important;
  background: var(--accent-green-soft) !important;
}

#file-upload p, #file-upload span {
  color: var(--text-secondary) !important;
}

#file-upload svg {
  color: var(--accent-green) !important;
}

/* ========== 按钮样式 ========== */
button, .gradio-button {
  border-radius: var(--radius-md) !important;
  border: 1px solid var(--border-medium) !important;
  color: var(--text-primary) !important;
  background: var(--bg-card) !important;
  font-weight: 500 !important;
  transition: all 0.2s ease !important;
  font-size: 13px !important;
}

button:hover, .gradio-button:hover {
  transform: translateY(-1px) !important;
  border-color: var(--accent-green-light) !important;
  box-shadow: var(--shadow-soft) !important;
}

button:active, .gradio-button:active {
  transform: translateY(0) !important;
}

#build-btn, #build-btn button {
  background: linear-gradient(135deg, #7ab88a, #5a8f6a) !important;
  color: white !important;
  border: none !important;
  font-weight: 600 !important;
  width: 100%;
}

#build-btn:hover, #build-btn button:hover {
  box-shadow: 0 4px 16px rgba(90, 143, 106, 0.35) !important;
}

#send-btn, #send-btn button {
  background: linear-gradient(135deg, #7ab88a, #5a8f6a) !important;
  color: white !important;
  border: none !important;
  font-weight: 600 !important;
}

#send-btn:hover, #send-btn button:hover {
  box-shadow: 0 4px 16px rgba(90, 143, 106, 0.35) !important;
}

#clear-btn, #clear-btn button {
  background: var(--bg-secondary) !important;
}

.quick-btn button {
  width: 100%;
  text-align: left !important;
  justify-content: flex-start !important;
  padding-left: 12px !important;
  background: var(--bg-card) !important;
  border: 1px solid var(--border-light) !important;
}

.quick-btn button:hover {
  background: var(--accent-green-soft) !important;
  border-color: var(--accent-green-light) !important;
}

/* ========== 聊天区头部 ========== */
.chat-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border-light);
  margin-bottom: 16px;
}

.chat-title h1 {
  margin: 0;
  font-size: 24px;
  color: var(--text-primary);
  font-weight: 700;
}

.chat-title p {
  margin: 6px 0 0;
  color: var(--text-muted);
  font-size: 13px;
}

.status-badge {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 14px;
  border-radius: 999px;
  background: var(--accent-green-soft);
  color: var(--accent-green-dark);
  font-size: 12px;
  font-weight: 500;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #5a8f6a;
  animation: pulse 2s ease-in-out infinite;
}

@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.6; transform: scale(1.2); }
}

/* ========== 聊天机器人 ========== */
#chatbot {
  border: 1px solid var(--border-light) !important;
  border-radius: var(--radius-lg) !important;
  background: var(--bg-secondary) !important;
}

#chatbot .bubble,
#chatbot [class*="bubble"] {
  border-radius: var(--radius-lg) !important;
  padding: 12px 16px !important;
  max-width: 85% !important;
  line-height: 1.7 !important;
  font-size: 14px !important;
}

#chatbot .user .bubble,
#chatbot [class*="user"] .bubble {
  background: linear-gradient(135deg, #7ab88a, #5a8f6a) !important;
  color: white !important;
  border: none !important;
}

#chatbot .bot .bubble,
#chatbot [class*="bot"] .bubble,
#chatbot [class*="assistant"] .bubble {
  background: var(--bg-card) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border-light) !important;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
}

#chatbot h3 {
  color: var(--accent-green-dark);
  margin-top: 12px;
  margin-bottom: 8px;
  font-size: 15px;
}

#chatbot ul, #chatbot ol {
  padding-left: 1.4em;
  margin: 8px 0;
}

#chatbot li {
  margin-bottom: 4px;
}

#chatbot blockquote {
  border-left: 3px solid var(--accent-gold);
  padding-left: 12px;
  margin: 12px 0;
  color: var(--text-secondary);
  background: var(--accent-gold-soft);
  padding: 10px 12px;
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
}

#chatbot code {
  background: var(--bg-secondary);
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 13px;
}

/* ========== 输入区 ========== */
#input-dock {
  margin-top: 14px;
  padding: 12px;
  border: 1px solid var(--border-light);
  border-radius: var(--radius-xl);
  background: var(--bg-card);
  box-shadow: var(--shadow-soft);
}

#chat-input textarea,
textarea#chat-input {
  border: 1px solid var(--border-light) !important;
  border-radius: var(--radius-lg) !important;
  background: var(--bg-secondary) !important;
  color: var(--text-primary) !important;
  font-size: 14px !important;
  line-height: 1.6 !important;
  padding: 14px !important;
}

#chat-input textarea:focus,
textarea#chat-input:focus {
  border-color: var(--accent-green-light) !important;
  box-shadow: 0 0 0 3px rgba(122, 184, 138, 0.15) !important;
}

#chat-input textarea::placeholder {
  color: var(--text-muted) !important;
}

/* ========== 右侧面板 ========== */
.panel-header {
  margin-bottom: 16px;
}

.panel-eyebrow {
  font-size: 10px;
  font-weight: 600;
  color: var(--accent-green);
  text-transform: uppercase;
  letter-spacing: 0.12em;
}

.panel-title {
  font-size: 20px;
  font-weight: 700;
  color: var(--text-primary);
  margin-top: 4px;
}

/* 统计卡片 */
.stats-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  margin-bottom: 16px;
}

.stat-card {
  background: var(--bg-secondary);
  border-radius: var(--radius-md);
  padding: 12px;
  text-align: center;
  border: 1px solid var(--border-light);
}

.stat-value {
  font-size: 22px;
  font-weight: 700;
  color: var(--accent-green-dark);
}

.stat-label {
  font-size: 11px;
  color: var(--text-muted);
  margin-top: 2px;
}

/* 每日贴士 */
.tip-card {
  background: linear-gradient(135deg, var(--accent-green-soft), var(--accent-gold-soft));
  border-radius: var(--radius-lg);
  padding: 14px;
  margin-bottom: 14px;
  border: 1px solid rgba(122, 184, 138, 0.2);
}

.tip-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--accent-green-dark);
  margin-bottom: 6px;
}

.tip-content {
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.6;
}

/* 常见问题 */
.question-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.question-item {
  padding: 10px 12px;
  background: var(--bg-secondary);
  border-radius: var(--radius-md);
  font-size: 13px;
  color: var(--text-secondary);
  cursor: pointer;
  transition: all 0.2s ease;
  border: 1px solid transparent;
}

.question-item:hover {
  background: var(--accent-green-soft);
  color: var(--accent-green-dark);
  border-color: var(--accent-green-light);
}

/* 图片上传区 */
.image-upload-area {
  background: var(--bg-secondary);
  border-radius: var(--radius-lg);
  padding: 14px;
  margin-bottom: 14px;
  border: 1px solid var(--border-light);
}

.image-upload-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
}

.image-upload-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.vision-tag {
  font-size: 10px;
  padding: 3px 8px;
  border-radius: 999px;
  background: var(--accent-teal-soft);
  color: var(--accent-teal);
  font-weight: 600;
}

#image-input, #image-input * {
  background: transparent !important;
  border: none !important;
}

#image-input [class*="image-container"],
#image-input [class*="upload"] {
  border-radius: var(--radius-md) !important;
  border: 2px dashed var(--border-medium) !important;
}

.image-hint {
  font-size: 11px;
  color: var(--text-muted);
  margin-top: 8px;
  line-height: 1.5;
}

/* 用户画像 */
.profile-inputs {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

#age-input, #gender-input, #health-input,
#age-input *, #gender-input *, #health-input * {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-light) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text-primary) !important;
  font-size: 13px !important;
}

#save-profile-btn, #save-profile-btn button {
  background: var(--accent-green-soft) !important;
  color: var(--accent-green-dark) !important;
  border: 1px solid var(--accent-green-light) !important;
  font-weight: 500 !important;
}

.profile-status {
  font-size: 12px;
  color: var(--text-muted);
  padding: 8px;
  background: var(--bg-secondary);
  border-radius: var(--radius-sm);
  margin-top: 8px;
}

/* 快捷操作 */
.quick-actions {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

/* 响应式 */
@media (max-width: 1100px) {
  #right-panel {
    display: none !important;
  }
}

@media (max-width: 768px) {
  #app-shell {
    width: calc(100vw - 16px);
    margin: 8px auto !important;
  }
  
  #left-rail {
    min-width: 100% !important;
    max-width: 100% !important;
    height: auto;
    position: relative !important;
    top: 0;
  }
  
  .chat-title h1 {
    font-size: 20px;
  }
}

/* Markdown 内容优化 */
.prose {
  color: var(--text-primary) !important;
}

.prose h1, .prose h2, .prose h3 {
  color: var(--accent-green-dark) !important;
}

.prose strong {
  color: var(--text-primary) !important;
}

.prose a {
  color: var(--accent-green) !important;
}
"""

APP_JS = r"""
() => {
  if (window.__healthAppBooted) return;
  window.__healthAppBooted = true;
  
  // 绑定快捷问题点击
  const bindQuickQuestions = () => {
    document.querySelectorAll("[data-question]").forEach((el) => {
      if (el.dataset.bound) return;
      el.dataset.bound = "1";
      el.addEventListener("click", () => {
        const textarea = document.querySelector("#chat-input textarea");
        if (!textarea) return;
        textarea.value = el.dataset.question || "";
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
        textarea.focus();
      });
    });
  };
  
  // 绑定导航
  const bindNav = () => {
    document.querySelectorAll(".nav-item[data-target]").forEach((link) => {
      if (link.dataset.navBound) return;
      link.dataset.navBound = "1";
      link.addEventListener("click", (e) => {
        e.preventDefault();
        document.querySelectorAll(".nav-item").forEach(i => i.classList.remove("active"));
        link.classList.add("active");
        const target = document.getElementById(link.dataset.target);
        if (target) {
          target.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    });
  };
  
  // 初始化
  bindQuickQuestions();
  bindNav();
  
  // 定时重新绑定（Gradio 会重新渲染元素）
  setInterval(bindQuickQuestions, 1500);
  setInterval(bindNav, 1500);
}
"""

# ===================== HTML 片段 =====================
LEFT_NAV_HTML = """
<div class="brand-section">
  <div class="brand-lockup">
    <div class="brand-logo">🌿</div>
    <div class="brand-text">
      <strong>润生堂</strong>
      <small>AI 养生顾问</small>
    </div>
  </div>
</div>

<div class="nav-section">
  <div class="nav-title">功能导航</div>
  <div class="nav-item active" data-target="chat-panel">
    <span class="nav-icon">💬</span>
    <span>智能问答</span>
  </div>
  <div class="nav-item" data-target="profile-area">
    <span class="nav-icon">👤</span>
    <span>健康档案</span>
  </div>
  <div class="nav-item" data-target="knowledge-area">
    <span class="nav-icon">📚</span>
    <span>知识库</span>
  </div>
  <div class="nav-item" data-target="image-area">
    <span class="nav-icon">📷</span>
    <span>舌象分析</span>
  </div>
</div>
"""

CHAT_HEADER_HTML = """
<div class="chat-header">
  <div class="chat-title">
    <h1>🌿 健康养生智能顾问</h1>
    <p>基于传统中医理论与现代养生知识，为您提供专业的健康调理建议</p>
  </div>
  <div class="status-badge">
    <span class="status-dot"></span>
    <span>在线服务中</span>
  </div>
</div>
"""

RIGHT_PANEL_TOP_HTML = """
<div class="panel-header">
  <div class="panel-eyebrow">WELLNESS DASHBOARD</div>
  <div class="panel-title">今日养生</div>
</div>

<div class="stats-grid">
  <div class="stat-card">
    <div class="stat-value" id="stat-conversations">0</div>
    <div class="stat-label">本次咨询</div>
  </div>
  <div class="stat-card">
    <div class="stat-value">🌱</div>
    <div class="stat-label">养生状态</div>
  </div>
</div>
"""

def get_daily_tip_html():
    import random
    tip = random.choice(DAILY_TIPS)
    return f"""
<div class="tip-card">
  <div class="tip-title">💡 {tip['title']}</div>
  <div class="tip-content">{tip['content']}</div>
</div>
"""

def get_common_questions_html():
    items = ""
    for q in COMMON_QUESTIONS:
        items += f'<div class="question-item" data-question="{q}">❓ {q}</div>\n'
    return f"""
<div class="side-card">
  <div class="card-header">
    <span class="card-title">常见问题</span>
    <span class="card-badge">热门</span>
  </div>
  <div class="question-list">
    {items}
  </div>
</div>
"""

def get_season_tip_html():
    season = get_current_season()
    season_names = {"spring": "春季", "summer": "夏季", "autumn": "秋季", "winter": "冬季"}
    season_emoji = {"spring": "🌸", "summer": "☀️", "autumn": "🍂", "winter": "❄️"}
    tip = SEASON_TIPS[season]
    return f"""
<div class="tip-card">
  <div class="tip-title">{season_emoji[season]} {season_names[season]}养生要点</div>
  <div class="tip-content">{tip}</div>
</div>
"""

# ===================== 会话相关函数 =====================
def make_initial_sessions():
    sessions, current_id = create_session({})
    return sessions, current_id

def new_session(sessions):
    sessions, current_id = create_session(sessions or {})
    return (
        sessions,
        current_id,
        gr.update(choices=session_choices(sessions), value=current_id),
        [],
        current_session_label(sessions, current_id),
        "",
        None,
        get_session_stats(sessions, current_id),
    )

def switch_session(sessions, selected_id):
    sessions = sessions or {}
    current_id = int(selected_id or min(sessions.keys(), default=1))
    if current_id not in sessions:
        sessions, current_id = create_session(sessions)
    return current_id, sessions[current_id].get("history", []), current_session_label(sessions, current_id), "", None, get_session_stats(sessions, current_id)

def clear_current_session(sessions, current_id):
    sessions = sessions or {}
    current_id = int(current_id or min(sessions.keys(), default=1))
    if current_id not in sessions:
        sessions, current_id = create_session(sessions)
    
    welcome_msg = [
        {"role": "assistant", "content": "👋 您好！我是**润生堂**的AI养生顾问。\n\n我可以帮您：\n- 🍵 **健康咨询**：解答各类养生调理问题\n- 📷 **舌象分析**：上传舌象图片获得调理建议\n- 📚 **知识库问答**：基于您上传的资料精准回答\n- 📋 **个性化建议**：填写健康档案获得更精准的建议\n\n您可以直接提问，或点击右侧「常见问题」快速开始～"}
    ]
    
    sessions[current_id].update({
        "name": f"对话{current_id}",
        "history": welcome_msg,
        "first_question": None,
        "dialog_state": "idle",
        "collected_info": DEFAULT_COLLECTED_INFO.copy(),
        "ask_step": 0,
        "message_count": 1,
    })
    return (
        welcome_msg,
        sessions,
        gr.update(choices=session_choices(sessions), value=current_id),
        current_session_label(sessions, current_id),
        "",
        None,
        get_session_stats(sessions, current_id),
    )

def save_profile(age, gender, health):
    profile = {
        "age": str(age or "").strip(),
        "gender": gender or "保密",
        "health": str(health or "").strip(),
    }
    summary = profile_to_text(profile) or "未填写画像。"
    logger.info(f"画像已更新 | {sanitize_for_log(summary)}")
    return profile, f"✅ 已保存：{summary}"

# ===================== Gradio 界面构建 =====================
initial_sessions, initial_session_id = make_initial_sessions()

with gr.Blocks(
    title="润生堂 - AI 健康养生顾问",
    fill_height=True,
    fill_width=True,
    analytics_enabled=False,
) as demo:
    # 状态变量
    sessions_state = gr.State(initial_sessions)
    current_session_state = gr.State(initial_session_id)
    user_profile_state = gr.State({"age": "", "gender": "保密", "health": ""})
    
    with gr.Row(elem_id="app-shell"):
        # ========== 左侧栏 ==========
        with gr.Column(elem_id="left-rail", scale=0, min_width=240):
            gr.HTML(LEFT_NAV_HTML)
            
            # 会话管理
            with gr.Column(elem_id="session-area"):
                gr.HTML('<div class="card-title" style="margin-bottom: 10px; font-size: 12px; color: #8a9a8c;">📁 对话历史</div>')
                current_session_display = gr.Markdown(
                    value=current_session_label(initial_sessions, initial_session_id),
                    elem_classes=["session-display"],
                )
                session_dropdown = gr.Dropdown(
                    choices=session_choices(initial_sessions),
                    value=initial_session_id,
                    label=None,
                    show_label=False,
                    container=False,
                    elem_id="session-dropdown",
                )
                new_session_btn = gr.Button("➕ 新建对话", size="sm")
            
            # 知识库上传
            with gr.Column(elem_id="knowledge-area"):
                gr.HTML('<div style="margin: 16px 0 10px; font-size: 12px; color: #8a9a8c; font-weight: 600;">📚 知识库管理</div>')
                file_upload = gr.File(
                    file_count="multiple",
                    label=None,
                    show_label=False,
                    height=100,
                    elem_id="file-upload",
                )
                build_btn = gr.Button("构建知识库", elem_id="build-btn", size="sm")
                status_text = gr.Markdown(
                    value="*等待上传资料...*",
                    elem_classes=["profile-status"],
                )
            
            # 导出对话
            export_btn = gr.Button("📥 导出对话记录", size="sm")
            export_result = gr.Markdown(visible=False)
        
        # ========== 中间聊天区 ==========
        with gr.Column(elem_id="chat-panel", scale=1, min_width=480):
            gr.HTML(CHAT_HEADER_HTML)
            
            chatbot = gr.Chatbot(
                height="calc(100vh - 280px)",
                min_height=400,
                show_label=False,
                render_markdown=True,
                layout="bubble",
                value=[
                    {"role": "assistant", "content": "👋 您好！我是**润生堂**的AI养生顾问。\n\n我可以帮您：\n- 🍵 **健康咨询**：解答各类养生调理问题\n- 📷 **舌象分析**：上传舌象图片获得调理建议\n- 📚 **知识库问答**：基于您上传的资料精准回答\n- 📋 **个性化建议**：填写健康档案获得更精准的建议\n\n您可以直接提问，或点击右侧「常见问题」快速开始～"}
                ],
                elem_id="chatbot",
            )
            
            with gr.Row(elem_id="input-dock"):
                msg = gr.Textbox(
                    placeholder="请输入您的健康问题，例如：最近睡眠不好怎么调理？",
                    show_label=False,
                    lines=2,
                    max_lines=6,
                    autofocus=True,
                    container=False,
                    scale=8,
                    elem_id="chat-input",
                )
                send_btn = gr.Button("发送", variant="primary", scale=1, min_width=80, elem_id="send-btn", size="lg")
                clear = gr.Button("清空", scale=1, min_width=70, elem_id="clear-btn", size="sm")
        
        # ========== 右侧面板 ==========
        with gr.Column(elem_id="right-panel", scale=0, min_width=280):
            gr.HTML(RIGHT_PANEL_TOP_HTML)
            
            # 对话统计
            session_stats = gr.Markdown(
                value=get_session_stats(initial_sessions, initial_session_id),
                elem_classes=["side-card"],
            )
            
            # 时令养生
            gr.HTML(get_season_tip_html())
            
            # 每日贴士
            gr.HTML(get_daily_tip_html())
            
            # 图片上传
            with gr.Column(elem_id="image-area"):
                with gr.Column(elem_classes=["image-upload-area"]):
                    gr.HTML("""
                    <div class="image-upload-header">
                      <span class="image-upload-title">📷 舌象/食材识别</span>
                      <span class="vision-tag">AI Vision</span>
                    </div>
                    """)
                    image_input = gr.Image(
                        type="filepath",
                        label=None,
                        show_label=False,
                        height=120,
                        elem_id="image-input",
                    )
                    gr.HTML('<div class="image-hint">支持上传舌象、食材等健康相关图片，发送问题时会自动识别分析</div>')
            
            # 常见问题
            gr.HTML(get_common_questions_html())
            
            # 用户画像
            with gr.Column(elem_id="profile-area"):
                with gr.Column(elem_classes=["side-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom: 12px;">👤 个人健康档案</div>')
                    with gr.Column(elem_classes=["profile-inputs"]):
                        age_input = gr.Textbox(
                            placeholder="年龄",
                            label=None,
                            show_label=False,
                            container=False,
                            elem_id="age-input",
                        )
                        gender_input = gr.Dropdown(
                            choices=["保密", "男", "女"],
                            value="保密",
                            label=None,
                            show_label=False,
                            container=False,
                            elem_id="gender-input",
                        )
                        health_input = gr.Textbox(
                            placeholder="健康关注点（如：失眠、脾胃弱）",
                            label=None,
                            show_label=False,
                            lines=2,
                            max_lines=3,
                            container=False,
                            elem_id="health-input",
                        )
                    save_profile_btn = gr.Button("保存档案", elem_id="save-profile-btn", size="sm")
                    profile_status = gr.Markdown(value="*填写后可获得更精准的养生建议*", elem_classes=["profile-status"])
            
            # 快捷操作
            gr.HTML('<div class="card-title" style="margin: 16px 0 10px; font-size: 12px; color: #8a9a8c;">⚡ 快捷调养方案</div>')
            with gr.Column(elem_classes=["quick-actions"]):
                quick_sleep = gr.Button("😴 睡眠调养", elem_classes=["quick-btn"], size="sm")
                quick_diet = gr.Button("🍵 饮食建议", elem_classes=["quick-btn"], size="sm")
                quick_motion = gr.Button("🧘 运动保健", elem_classes=["quick-btn"], size="sm")
                quick_constitution = gr.Button("🔍 体质测试", elem_classes=["quick-btn"], size="sm")
    
    # ========== 事件绑定 ==========
    # 知识库构建
    build_btn.click(build_knowledge_base, inputs=file_upload, outputs=status_text)
    
    # 发送消息
    msg.submit(
        respond,
        [msg, chatbot, sessions_state, current_session_state, user_profile_state, image_input],
        [msg, chatbot, sessions_state, session_dropdown, current_session_display, session_stats],
    )
    send_btn.click(
        respond,
        [msg, chatbot, sessions_state, current_session_state, user_profile_state, image_input],
        [msg, chatbot, sessions_state, session_dropdown, current_session_display, session_stats],
    )
    
    # 清空对话
    clear.click(
        clear_current_session,
        [sessions_state, current_session_state],
        [chatbot, sessions_state, session_dropdown, current_session_display, msg, image_input, session_stats],
    )
    
    # 新建会话
    new_session_btn.click(
        new_session,
        inputs=[sessions_state],
        outputs=[sessions_state, current_session_state, session_dropdown, chatbot, current_session_display, msg, image_input, session_stats],
    )
    
    # 切换会话
    session_dropdown.change(
        switch_session,
        inputs=[sessions_state, session_dropdown],
        outputs=[current_session_state, chatbot, current_session_display, msg, image_input, session_stats],
    )
    
    # 保存画像
    save_profile_btn.click(
        save_profile,
        inputs=[age_input, gender_input, health_input],
        outputs=[user_profile_state, profile_status],
    )
    
    # 快捷问题
    quick_sleep.click(lambda: "最近睡眠质量不好，容易醒、多梦，应该怎么从饮食和作息上调理？", outputs=msg)
    quick_diet.click(lambda: "脾胃虚弱，消化不好，平时饮食应该注意什么？有什么推荐的食疗方吗？", outputs=msg)
    quick_motion.click(lambda: "请根据中医养生原则，给我制定一个适合上班族的每日运动保健方案。", outputs=msg)
    quick_constitution.click(lambda: "我想了解一下中医九种体质的特点，以及如何判断自己属于哪种体质？", outputs=msg)
    
    # 导出对话
    export_btn.click(
        export_chat,
        inputs=[sessions_state, current_session_state],
        outputs=[export_result],
    )
    
    # 显示导出结果
    def show_export_result(result):
        return gr.update(value=result, visible=True)
    
    export_btn.click(
        show_export_result,
        inputs=[export_result],
        outputs=[export_result],
    )

# ===================== 启动 =====================
if __name__ == "__main__":
    if has_dashscope_key():
        embeddings = DashScopeEmbeddings(model="text-embedding-v2")
        try:
            db = load_chroma_store(embeddings)
            print("✅ 已加载现有向量知识库")
            schedule_bm25_rebuild()
        except Exception as e:
            db = None
            bm25_index = None
            bm25_docs = []
            bm25_sources = []
            print(f"ℹ️ 未找到现有知识库：{e}")
    else:
        db = None
        bm25_index = None
        bm25_docs = []
        bm25_sources = []
        print("⚠️ 未设置 DASHSCOPE_API_KEY，已跳过现有知识库加载。页面会正常启动，但问答/构建知识库前需要配置 .env。")
    
    launch_port = get_launch_port()
    print(f"🚀 润生堂养生助手启动中：http://127.0.0.1:{launch_port}")
    demo.queue().launch(
        server_port=launch_port,
        show_error=True,
        footer_links=[],
        css=APP_CSS,
        js=APP_JS,
        head=APP_HEAD,
        theme=gr.themes.Soft(),
    )
