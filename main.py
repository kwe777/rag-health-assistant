import os
import time
import threading
import socket
import warnings
import base64
import mimetypes
import asyncio
import logging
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

# 新增导入：用于 Refine 链
from langchain_classic.chains.summarize import load_summarize_chain

from rank_bm25 import BM25Okapi
import jieba
from dashscope import TextReRank, MultiModalConversation
import dashscope

from backend.app.services.health_tool_service import health_tool_service

load_dotenv()
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
if DASHSCOPE_API_KEY:
    os.environ["DASHSCOPE_API_KEY"] = DASHSCOPE_API_KEY
else:
    print("警告：未设置 DASHSCOPE_API_KEY，调用通义千问/DashScope 时会失败。请参考 .env.example 配置。")

# 日志：仅记录必要排障/优化字段，避免保存完整隐私信息。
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

# 初始化大模型（懒加载，避免未配置 API Key 时启动即崩溃）
llm = None


def has_dashscope_key():
    return bool(os.getenv("DASHSCOPE_API_KEY", "").strip())


def get_llm():
    global llm
    if not has_dashscope_key():
        return None
    if llm is None:
        llm = ChatTongyi(model="qwen-max", temperature=0.1)
    return llm

# 全局变量
db = None
bm25_index = None
bm25_docs = []

answer_cache = OrderedDict()
MAX_CACHE_SIZE = 200
rate_limit = defaultdict(list)
RATE_LIMIT = 10
RATE_WINDOW = 60
MAX_INPUT_LENGTH = 500

DISCLAIMER = "\n\n提示：以上内容仅用于健康养生科普，不能替代医生诊断；如症状持续、加重或出现急性不适，请及时就医。"

ENTITY_EXPANSION = {
    "头痛": "风寒头痛 肝阳头痛 血虚头痛 痰浊头痛",
    "失眠": "心肾不交失眠 肝火扰心失眠 心脾两虚失眠",
    "咳嗽": "风寒咳嗽 风热咳嗽 痰湿咳嗽 阴虚咳嗽",
    "便秘": "热秘 气秘 虚秘 冷秘",
    "腹痛": "胃寒腹痛 食积腹痛 气滞腹痛",
    "月经不调": "肝郁月经不调 血虚月经不调 肾虚月经不调",
    "腰痛": "寒湿腰痛 肾虚腰痛 血瘀腰痛",
    "头晕": "气血亏虚头晕 肝阳上亢头晕 痰湿中阻头晕",
    "胃痛": "寒邪犯胃 食滞胃痛 肝气犯胃 脾胃虚寒胃痛",
    "乏力": "气虚乏力 湿困乏力 阳虚乏力",
    "舌苔": "舌质 舌色 舌苔厚薄 齿痕 裂纹 舌象",
    "祛湿": "湿气 痰湿 脾虚 运化 饮食调理",
}

HEALTH_KEYWORDS = [
    "痛", "酸", "胀", "咳", "眠", "睡", "胃", "脾", "肝", "肾", "湿", "火", "寒", "热",
    "舌", "苔", "便秘", "腹泻", "乏力", "头晕", "月经", "养生", "调理", "饮食", "运动",
]

RED_FLAG_KEYWORDS = [
    "胸痛", "呼吸困难", "昏迷", "抽搐", "大出血", "剧烈头痛", "偏瘫", "高烧不退", "黑便", "咯血",
]

DEFAULT_COLLECTED_INFO = {
    "symptom": None,
    "duration": None,
    "accompany": None,
    "habits": None,
    "gender": None,
    "age": None,
}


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


def get_cache(cache_key):
    if cache_key in answer_cache:
        answer_cache.move_to_end(cache_key)
        return answer_cache[cache_key]
    return None


def set_cache(cache_key, answer):
    if len(answer_cache) >= MAX_CACHE_SIZE:
        answer_cache.popitem(last=False)
    answer_cache[cache_key] = answer


def is_rate_limited(client_id):
    now = time.time()
    requests = rate_limit[client_id]
    while requests and requests[0] < now - RATE_WINDOW:
        requests.pop(0)
    if len(requests) >= RATE_LIMIT:
        return True
    requests.append(now)
    return False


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


def create_session(sessions=None, name_prefix="对话"):
    sessions = sessions or {}
    new_id = max(sessions.keys(), default=0) + 1
    sessions[new_id] = {
        "name": f"{name_prefix}{new_id}",
        "history": [],
        "first_question": None,
        "dialog_state": "idle",
        "collected_info": DEFAULT_COLLECTED_INFO.copy(),
        "ask_step": 0,
    }
    return sessions, new_id


def get_session_display_name(session):
    first_question = (session.get("first_question") or "").strip()
    if first_question:
        summary = first_question[:18] + "..." if len(first_question) > 18 else first_question
        return f"{session.get('name', '对话')}：{summary}"
    return session.get("name", "对话")


def session_choices(sessions):
    return [(get_session_display_name(sessions[key]), key) for key in sorted(sessions)]


def profile_to_text(user_profile):
    if not user_profile:
        return ""
    parts = []
    age = str(user_profile.get("age") or "").strip()
    gender = str(user_profile.get("gender") or "").strip()
    health = str(user_profile.get("health") or "").strip()
    if age:
        parts.append(f"年龄：{age}")
    if gender and gender != "保密":
        parts.append(f"性别：{gender}")
    if health:
        parts.append(f"健康状况/关注点：{health}")
    return "；".join(parts)


# ===================== 文件上传 + 构建知识库 =====================
def build_knowledge_base(files):
    global db, bm25_index, bm25_docs

    if not has_dashscope_key():
        return "请先在 .env 中配置 DASHSCOPE_API_KEY，再构建知识库。"

    if not files:
        return "请先上传文件！"

    documents = []
    for file_path in files:
        try:
            if file_path.endswith(".pdf"):
                docs = PyPDFLoader(file_path).load()
            elif file_path.endswith(".docx"):
                docs = Docx2txtLoader(file_path).load()
            elif file_path.endswith(".txt") or file_path.endswith(".md"):
                docs = TextLoader(file_path, encoding="utf-8").load()
            else:
                continue
            documents.extend(docs)
        except Exception as e:
            error_msg = f"加载文件失败：{file_path}，错误详情：{str(e)}"
            print(error_msg)
            return f"加载失败：{error_msg}"

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，"]
    )
    texts = text_splitter.split_documents(documents)

    embeddings = DashScopeEmbeddings(model="text-embedding-v1")

    if db is not None:
        db.add_documents(texts)
        new_texts = [t.page_content for t in texts]
        bm25_docs.extend(new_texts)
        tokenized_docs = [list(jieba.cut(doc)) for doc in bm25_docs]
        bm25_index = BM25Okapi(tokenized_docs)
        print(f"已追加 {len(texts)} 个新片段，BM25 索引已更新")
    else:
        db = create_chroma_from_documents(texts, embeddings)
        bm25_docs = [t.page_content for t in texts]
        tokenized_docs = [list(jieba.cut(doc)) for doc in bm25_docs]
        bm25_index = BM25Okapi(tokenized_docs)
        print("已创建新知识库，BM25 索引已构建")

    return "知识库更新完成，可以开始提问了。"


def hybrid_search(query, db, bm25_index, bm25_docs, top_k=10):
    # 1. 向量检索
    vector_results = db.similarity_search_with_score(query, k=top_k)

    # 2. BM25 检索
    tokenized_query = list(jieba.cut(query))
    bm25_scores = bm25_index.get_scores(tokenized_query)
    if len(bm25_scores) == 0:
        return [doc for doc, _ in vector_results[:top_k]]

    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]

    # 3. 合并
    doc_map = {}
    for doc, score in vector_results:
        content = doc.page_content
        vec_sim = 1.0 / (1.0 + score)
        doc_map[content] = {'doc': doc, 'vector_score': vec_sim, 'bm25_score': 0.0}

    max_bm25 = bm25_scores.max() if bm25_scores.max() > 0 else 1.0
    for idx in top_bm25_indices:
        content = bm25_docs[idx]
        bm25_norm = bm25_scores[idx] / max_bm25
        if content in doc_map:
            doc_map[content]['bm25_score'] = bm25_norm
        else:
            fake_doc = Document(page_content=content)
            doc_map[content] = {'doc': fake_doc, 'vector_score': 0.0, 'bm25_score': bm25_norm}

    results = []
    for content, scores in doc_map.items():
        final_score = 0.6 * scores['vector_score'] + 0.4 * scores['bm25_score']
        results.append((scores['doc'], final_score))

    results.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in results[:top_k]]


def rerank(query, docs, top_k=5):
    if not docs:
        return []

    documents = [doc.page_content for doc in docs]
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


def rebuild_bm25_from_db():
    global bm25_index, bm25_docs

    if db is None:
        return

    try:
        all_data = db.get(include=["documents"])
        existing_docs = all_data.get("documents", [])
        if not existing_docs:
            print("知识库中暂无文档")
            return

        tokenized_docs = [list(jieba.cut(doc)) for doc in existing_docs]
        bm25_docs = existing_docs
        bm25_index = BM25Okapi(tokenized_docs)
        print(f"BM25 索引构建完成，共 {len(bm25_docs)} 个文档")
    except Exception as exc:
        bm25_docs = []
        bm25_index = None
        print(f"BM25 索引后台构建失败：{exc}")


def schedule_bm25_rebuild(delay_seconds=45):
    def worker():
        time.sleep(delay_seconds)
        rebuild_bm25_from_db()

    threading.Thread(target=worker, daemon=True).start()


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


# ===================== 多模态：图像分析 =====================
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
                {"text": "请用中文简要描述这张图片的内容，重点关注与健康、养生相关的特征。例如舌苔颜色、厚薄、裂纹、齿痕，或食材名称、新鲜度、烹饪状态等。不要做医学诊断。"}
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
    image_context = f"{base_message}\n{image_desc}"

    if any(keyword in image_context for keyword in ("舌", "舌象", "舌苔", "苔", "齿痕", "裂纹")):
        return (
            f"{base_message}\n\n"
            f"用户上传了一张舌象相关图片，图像识别结果如下：{image_desc}。"
            "请根据这张图片反映出的舌象特征，结合健康养生知识进行科普分析，并给出日常调理建议。"
        )

    return (
        f"{base_message}\n\n"
        f"用户上传了一张健康养生相关图片，图像识别结果如下：{image_desc}。"
        "请结合图片内容进行分析，并给出可执行的养生建议。"
    )


# ===================== 核心聊天函数（追问澄清）=====================
def current_session_label(sessions, current_id):
    session = sessions.get(current_id, {})
    return f"当前会话：{get_session_display_name(session)}"


async def _stream_answer(chat_history, answer, sessions, current_id):
    chat_history[-1]["content"] = ""
    chunk_size = 3 if len(answer) < 900 else 8
    delay = 0.012 if len(answer) < 900 else 0.004

    for index in range(0, len(answer), chunk_size):
        chat_history[-1]["content"] = answer[:index + chunk_size]
        sessions[current_id]["history"] = chat_history
        yield (
            "",
            chat_history,
            sessions,
            gr.update(choices=session_choices(sessions), value=current_id),
            current_session_label(sessions, current_id),
        )
        await asyncio.sleep(delay)


def retrieve_docs(query):
    if db is None:
        return []
    if bm25_index is None or not bm25_docs:
        candidates = db.similarity_search(query, k=10)
    else:
        candidates = hybrid_search(query, db, bm25_index, bm25_docs, top_k=10)
    return rerank(query, candidates, top_k=5)


async def call_llm(prompt):
    model = get_llm()
    if model is None:
        return "请先在 .env 中配置 DASHSCOPE_API_KEY，再使用智能问答功能。"
    response = await asyncio.to_thread(lambda: model.invoke([HumanMessage(content=prompt)]))
    return response.content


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
        yield "", chat_history, sessions, gr.update(), current_session_label(sessions, current_id)
        return

    if not message and image_path:
        message = "请根据我上传的图片提供健康养生相关分析和建议。"

    if len(message) > MAX_INPUT_LENGTH:
        display_message = message[:MAX_INPUT_LENGTH] + "..."
        answer = f"问题过长，请控制在 {MAX_INPUT_LENGTH} 字以内。"
        chat_history.append({"role": "user", "content": display_message})
        chat_history.append({"role": "assistant", "content": answer})
        session["history"] = chat_history
        logger.warning(f"输入过长 | IP:{client_id} | 会话:{current_id} | 长度:{len(message)}")
        yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id)
        return

    if is_rate_limited(client_id):
        answer = "请求过于频繁，请稍后再试。"
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})
        session["history"] = chat_history
        logger.warning(f"频率限制触发 | IP:{client_id} | 会话:{current_id}")
        yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id)
        return

    if not session.get("first_question"):
        session["first_question"] = message
        session["name"] = f"对话{current_id}"

    profile_text = profile_to_text(user_profile)
    display_message = message if not image_path else f"{message}\n\n[已上传图片，正在进行图像观察]"
    prior_history = chat_history[-4:]
    initial_tool_results = health_tool_service.run_tools(message, user_profile)

    if health_tool_service.is_tool_capability_question(message):
        answer = health_tool_service.capability_response()
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})
        session["history"] = chat_history
        choices = [(get_session_display_name(sessions[k]), k) for k in sessions]
        yield "", chat_history, sessions, gr.update(choices=choices, value=current_id), current_session_label(sessions, current_id)
        return

    if not image_path and not initial_tool_results:
        cache_key = f"text::{message}::profile::{profile_text}"
        cached = get_cache(cache_key)
        if cached:
            chat_history.append({"role": "user", "content": message})
            chat_history.append({"role": "assistant", "content": cached})
            session["history"] = chat_history
            logger.info(f"缓存命中 | IP:{client_id} | 会话:{current_id} | 问题:{sanitize_for_log(message)}")
            yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id)
            return

    if db is None and not image_path and not initial_tool_results:
        answer = "请先上传并构建知识库。"
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})
        session["history"] = chat_history
        logger.info(f"知识库未就绪 | IP:{client_id} | 会话:{current_id} | 问题:{sanitize_for_log(message)}")
        yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id)
        return

    chat_history.append({"role": "user", "content": display_message})
    status = "正在分析图片并检索健康资料..." if image_path else "正在检索健康资料..."
    if db is None and image_path:
        status = "正在分析图片..."
    elif db is None and initial_tool_results:
        status = "正在调用健康计算工具..."
    chat_history.append({"role": "assistant", "content": status})
    session["history"] = chat_history
    yield "", chat_history, sessions, gr.update(choices=session_choices(sessions), value=current_id), current_session_label(sessions, current_id)

    try:
        image_desc = ""
        image_hint = "本轮未上传图片。"
        final_query = message

        if image_path:
            logger.info(f"开始图片分析 | IP:{client_id} | 会话:{current_id}")
            image_desc = await asyncio.to_thread(analyze_image, image_path)
            if image_desc and not is_image_analysis_error(image_desc):
                image_hint = (
                    "用户上传了图片。你看到的是图像识别后的内容，回答时使用“根据你上传的图片”或“从图片来看”。"
                    "图片识别结果仅作健康养生科普参考，不可替代医生诊断。"
                )
                final_query = build_image_augmented_query(message, image_desc)
            else:
                final_query = f"{message}\n\n图片识别未成功：{image_desc or '未获得有效图片描述'}"
                logger.warning(f"图片分析未成功 | IP:{client_id} | 会话:{current_id} | {sanitize_for_log(image_desc)}")

        expanded_query = expand_query(final_query)
        tool_results = health_tool_service.run_tools(final_query, user_profile)
        tool_context = health_tool_service.format_for_prompt(tool_results)
        tool_catalog = health_tool_service.format_catalog_for_prompt()
        if tool_results and not image_path and not is_health_query(final_query):
            answer = health_tool_service.direct_answer(tool_results)
            log_docs = "工具直接回答"
            logger.info(
                f"回答完成 | IP:{client_id} | 会话:{current_id} | 查询:{sanitize_for_log(final_query)} | "
                f"检索片段:{log_docs} | 回答:{sanitize_for_log(answer)}"
            )
            async for payload in _stream_answer(chat_history, answer, sessions, current_id):
                yield payload
            return

        if tool_results and db is None:
            top_docs = []
        elif tool_results and not is_health_query(final_query) and not image_path:
            top_docs = []
        else:
            top_docs = await asyncio.to_thread(retrieve_docs, expanded_query)
        context = "\n\n---\n\n".join([doc.page_content for doc in top_docs]) if top_docs else "暂无相关知识库资料。"

        history_text = ""
        for turn in prior_history:
            speaker = "用户" if turn["role"] == "user" else "助手"
            history_text += f"{speaker}：{turn['content']}\n"

        red_flag_rule = (
            "用户描述包含可能需要及时就医的危险信号。回答开头先提示尽快就医或寻求专业医生帮助，再给一般性养生注意事项。"
            if has_red_flag(final_query)
            else "如果用户描述出现胸痛、呼吸困难、昏迷、抽搐、大出血、偏瘫、高烧不退等危险信号，应优先建议就医。"
        )

        full_prompt = f"""你是一个专业、谨慎的健康养生科普助手。请根据【参考资料】和【用户背景】回答问题。

规则：
1. 回答必须以健康科普和日常养生建议为边界，不做确定性医学诊断，不承诺疗效。
2. 如果问题过于模糊，先礼貌追问具体方向，如饮食、运动、睡眠、穴位、症状持续时间、伴随症状等。
3. 优先结合用户画像，年龄、性别、健康状况会影响措辞和建议强度。
4. 严格基于参考资料综合回答；资料没有覆盖时说明“根据现有资料无法回答”，但可建议补充资料或咨询专业人士。
5. 如果用户上传了图片，请结合图片识别结果和参考资料；不要说成用户自己文字描述。
6. 你具备【可用健康工具】中列出的内置工具调用能力；如果用户询问你能否调用工具，请如实说明可调用这些内置健康工具，但未接入联网搜索、天气、地图、日历等外部平台工具。
7. 如果触发了健康计算工具，请优先引用【工具调用结果】中的确定性计算结果，但不要把它当作医学诊断。
8. {red_flag_rule}
9. 建议按“观察/可能相关因素/日常调理/需要就医的情况”组织，保持简洁、可执行。

【用户背景】
{profile_text or "用户未填写画像。"}

【历史对话】
{history_text or "暂无历史对话。"}

【图片处理提示】
{image_hint}

【可用健康工具】
{tool_catalog}

【工具调用结果】
{tool_context}

【参考资料】
{context}

【用户当前问题】
{final_query}

助手："""

        answer = await call_llm(full_prompt)
        if (is_health_query(final_query) or image_path) and "不能替代医生诊断" not in answer:
            answer += DISCLAIMER

        if not image_path:
            set_cache(f"text::{message}::profile::{profile_text}", answer)

        log_docs = " | ".join([sanitize_for_log(doc.page_content, 50) for doc in top_docs[:3]]) if top_docs else "无"
        logger.info(
            f"回答完成 | IP:{client_id} | 会话:{current_id} | 查询:{sanitize_for_log(final_query)} | "
            f"检索片段:{log_docs} | 回答:{sanitize_for_log(answer)}"
        )
    except Exception as exc:
        logger.exception(f"回答失败 | IP:{client_id} | 会话:{current_id} | 问题:{sanitize_for_log(message)}")
        answer = f"暂时无法完成回复：{exc}"

    async for payload in _stream_answer(chat_history, answer, sessions, current_id):
        yield payload


# ===================== Gradio 界面 =====================
APP_CSS = """
.gradio-container {
    width: 100% !important; box-sizing: border-box;
    --leaf: #236752;
    --line: #c6d7ca;

    max-width: 1160px !important;
    margin-inline: auto !important;
    padding: clamp(12px, 3vw, 36px) !important;
}
.gradio-container > .main { padding: 0 !important; }
.gradio-container .html-container:has(#masthead) { padding: 0; }
#masthead {
    background: #193e34; border-radius: 18px; padding: 20px 28px;
    color: #f7faf4; display: flex; align-items: center; gap: 16px;
}
#masthead .mark {
    width: 30px; height: 34px; position: relative; flex: none;
    border-bottom: 2px solid #b6cf9d;
}
#masthead .mark::before, #masthead .mark::after {
    content: ""; position: absolute; width: 13px; height: 23px;
    border-radius: 0 14px 0 14px; background: #b6cf9d; top: 7px; left: 1px;
}
#masthead .mark::after { transform: scaleX(-1); left: 15px; top: 2px; }
#masthead h1 { margin: 0; color: inherit; font: 600 clamp(20px, 3vw, 28px)/1.35 Georgia, "Songti SC", SimSun, serif; }
#workspace-tabs { margin-top: 6px; }
#workspace-tabs > .tab-nav { gap: 10px; }
#workspace-tabs > .tabitem { padding: 16px 0 0; border: 0; }
#workspace-tabs .tab-nav button { min-height: 44px; }
#conversation-layout { align-items: flex-start; gap: 20px; }
#conversation-main, #session-tools, .form-panel { min-width: 0 !important; }
#session-tools, .form-panel {
    border: 1px solid var(--line); border-radius: 14px; padding: 18px;
}
#session-tools { flex: 0 0 230px !important; background: var(--block-background-fill); }
#session-tools h2, .form-panel h2 { font-size: 18px; margin: 0; }
#chatbot { border: 1px solid var(--line); border-radius: 16px; }
#conversation-main { gap: 10px; }
#composer { align-items: flex-end; flex-wrap: nowrap; gap: 10px; }
#composer textarea { min-height: 50px; }
#send-btn, #build-btn, #save-profile-btn {
    background: var(--leaf); color: white; border: 1px solid var(--leaf); box-shadow: none;
}
#send-btn { flex: 0 0 80px !important; height: 50px; }
#send-btn:hover, #build-btn:hover, #save-profile-btn:hover { background: #194d3d; }
#quick-actions { display: grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap: 8px; }
#quick-actions button { min-width: 0 !important; min-height: 38px; border-radius: 20px; }
.form-panel { max-width: 740px; }
#clear-btn { color: var(--body-text-color-subdued); }
.gradio-container :focus-visible { outline: 3px solid #578f70; outline-offset: 2px; }
@media (max-width: 760px) {
    #conversation-layout { flex-direction: column; }
    #session-tools, #conversation-main { width: 100%; flex: auto !important; }
    #masthead { padding: 16px; }
    #quick-actions { grid-template-columns: repeat(2,minmax(0,1fr)); }
    #chatbot { height: clamp(205px, 32dvh, 320px) !important; }
}
"""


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
    )


def switch_session(sessions, selected_id):
    sessions = sessions or {}
    current_id = int(selected_id or min(sessions.keys(), default=1))
    if current_id not in sessions:
        sessions, current_id = create_session(sessions)
    return current_id, sessions[current_id].get("history", []), current_session_label(sessions, current_id), "", None


def clear_current_session(sessions, current_id):
    sessions = sessions or {}
    current_id = int(current_id or min(sessions.keys(), default=1))
    if current_id not in sessions:
        sessions, current_id = create_session(sessions)
    sessions[current_id].update({
        "name": f"对话{current_id}",
        "history": [],
        "first_question": None,
        "dialog_state": "idle",
        "collected_info": DEFAULT_COLLECTED_INFO.copy(),
        "ask_step": 0,
    })
    return (
        [],
        sessions,
        gr.update(choices=session_choices(sessions), value=current_id),
        current_session_label(sessions, current_id),
        "",
        None,
    )


def save_profile(age, gender, health):
    profile = {
        "age": str(age or "").strip(),
        "gender": gender or "保密",
        "health": str(health or "").strip(),
    }
    summary = profile_to_text(profile) or "未填写画像。"
    logger.info(f"画像已更新 | {sanitize_for_log(summary)}")
    return profile, f"已保存：{summary}"


initial_sessions, initial_session_id = make_initial_sessions()

with gr.Blocks(
    title="健康养生 AI 对话助手",
    fill_height=False,
    fill_width=True,
    analytics_enabled=False,
) as demo:
    sessions_state = gr.State(initial_sessions)
    current_session_state = gr.State(initial_session_id)
    user_profile_state = gr.State({"age": "", "gender": "保密", "health": ""})

    gr.HTML('<header id="masthead"><span class="mark" aria-hidden="true"></span><h1>润生堂 · 健康养生助手</h1></header>')
    with gr.Tabs(elem_id="workspace-tabs"):
        with gr.Tab("健康问答"):
            with gr.Row(elem_id="conversation-layout"):
                with gr.Column(scale=4, min_width=260, elem_id="conversation-main"):
                    chatbot = gr.Chatbot(
                        height="clamp(225px, 35dvh, 460px)",
                        show_label=False, label="对话记录", layout="bubble",
                        placeholder="今天想聊些什么？从下方选个话题，或直接提问。",
                        elem_id="chatbot",
                    )
                    with gr.Row(elem_id="quick-actions"):
                        quick_sleep = gr.Button("睡眠调养", min_width=0)
                        quick_diet = gr.Button("饮食建议", min_width=0)
                        quick_motion = gr.Button("日常运动", min_width=0)
                        quick_plan = gr.Button("一周计划", min_width=0)
                    with gr.Row(elem_id="composer"):
                        msg = gr.Textbox(label="你的问题", show_label=False, container=False,
                                         placeholder="输入你的问题…", lines=1, max_lines=5, min_width=80)
                        send_btn = gr.Button("发送", variant="primary", min_width=64, elem_id="send-btn")
                    with gr.Accordion("随问题附上图片", open=False):
                        image_input = gr.Image(type="filepath", label="图片将在发送问题时一并分析", height=170)
                with gr.Column(scale=1, min_width=180, elem_id="session-tools"):
                    gr.Markdown("## 会话管理")
                    session_dropdown = gr.Dropdown(
                        choices=session_choices(initial_sessions), value=initial_session_id,
                        label="切换会话", interactive=True,
                    )
                    current_session_display = gr.Markdown(
                        value=current_session_label(initial_sessions, initial_session_id), visible=False,
                    )
                    new_session_btn = gr.Button("新建会话")
                    with gr.Accordion("清理当前会话", open=False):
                        gr.Markdown("清空后将移除本次对话记录。")
                        clear = gr.Button("确认清空当前会话", elem_id="clear-btn")
        with gr.Tab("知识库"):
            with gr.Column(elem_classes=["form-panel"]):
                gr.Markdown("## 参考资料")
                file_upload = gr.File(
                    file_count="multiple", file_types=[".pdf", ".docx", ".txt", ".md"],
                    label="上传资料（PDF、Word .docx、TXT 或 Markdown）", height=156,
                )
                build_btn = gr.Button("构建知识库", variant="primary", elem_id="build-btn")
                status_text = gr.Markdown("选好文件后，点击构建知识库。")
        with gr.Tab("个人资料"):
            with gr.Column(elem_classes=["form-panel"]):
                gr.Markdown("## 问答偏好\n填写后，回答会参考你的个人情况。所有字段均可选。")
                with gr.Row():
                    age_input = gr.Textbox(label="年龄", placeholder="例如 30", min_width=120)
                    gender_input = gr.Dropdown(choices=["保密", "男", "女"], value="保密", label="性别", min_width=120)
                health_input = gr.Textbox(label="健康关注点", placeholder="例如：想改善睡眠习惯", lines=2)
                save_profile_btn = gr.Button("保存资料", variant="primary", elem_id="save-profile-btn")
                profile_status = gr.Markdown("资料仅在本次页面会话中生效。")

    build_btn.click(build_knowledge_base, inputs=file_upload, outputs=status_text)
    msg.submit(
        respond,
        [msg, chatbot, sessions_state, current_session_state, user_profile_state, image_input],
        [msg, chatbot, sessions_state, session_dropdown, current_session_display],
    )
    send_btn.click(
        respond,
        [msg, chatbot, sessions_state, current_session_state, user_profile_state, image_input],
        [msg, chatbot, sessions_state, session_dropdown, current_session_display],
    )
    clear.click(
        clear_current_session,
        [sessions_state, current_session_state],
        [chatbot, sessions_state, session_dropdown, current_session_display, msg, image_input],
    )
    new_session_btn.click(
        new_session,
        inputs=[sessions_state],
        outputs=[sessions_state, current_session_state, session_dropdown, chatbot, current_session_display, msg, image_input],
    )
    session_dropdown.change(
        switch_session,
        inputs=[sessions_state, session_dropdown],
        outputs=[current_session_state, chatbot, current_session_display, msg, image_input],
    )
    save_profile_btn.click(
        save_profile,
        inputs=[age_input, gender_input, health_input],
        outputs=[user_profile_state, profile_status],
    )
    quick_sleep.click(lambda: "最近睡眠浅、容易醒，适合从作息和饮食上怎样调理？", outputs=msg)
    quick_diet.click(lambda: "最近脾胃不太舒服，日常饮食应该注意什么？", outputs=msg)
    quick_motion.click(lambda: "请根据养生原则，给我一个温和的每日运动节律建议。", outputs=msg)
    quick_plan.click(lambda: "请结合睡眠、饮食、运动，给我制定一个一周养生计划。", outputs=msg)

# 启动
if __name__ == "__main__":
    if has_dashscope_key():
        embeddings = DashScopeEmbeddings(model="text-embedding-v1")

        try:
            db = load_chroma_store(embeddings)
            print("已加载现有向量知识库")
            schedule_bm25_rebuild()
        except Exception as e:
            db = None
            bm25_index = None
            bm25_docs = []
            print(f"未找到现有知识库：{e}")
    else:
        db = None
        bm25_index = None
        bm25_docs = []
        print("未设置 DASHSCOPE_API_KEY，已跳过现有知识库加载。页面会正常启动，但问答/构建知识库前需要配置 .env。")

    launch_port = get_launch_port()
    print(f"准备启动服务：http://127.0.0.1:{launch_port}")
    demo.queue().launch(
        server_port=launch_port,
        show_error=True,
        footer_links=[],
        css=APP_CSS,
        theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate"),
    )
