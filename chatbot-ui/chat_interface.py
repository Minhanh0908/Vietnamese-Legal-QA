"""
chat_interface.py — v5
- Dedup sources theo URL
- Markdown render đúng cho câu trả lời
"""

import re
import time
import uuid
import requests
from urllib.parse import urlparse
import streamlit as st

BACKEND_URL = "http://localhost:8002"
BOT_ID      = "bot_Legal_VN"

st.set_page_config(
    page_title="Trợ lý Hành chính công",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

section[data-testid="stSidebar"] > div:first-child { background:#0f2d52; padding:0; }
section[data-testid="stSidebar"] * { color:rgba(255,255,255,0.85) !important; }
section[data-testid="stSidebar"] .stButton > button {
    background:rgba(255,255,255,0.07) !important;
    border:0.5px solid rgba(255,255,255,0.15) !important;
    color:rgba(255,255,255,0.8) !important;
    border-radius:7px !important; font-size:12px !important;
    padding:7px 14px !important; width:100%; text-align:left;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background:rgba(255,255,255,0.13) !important;
}

.chead {
    display:flex; align-items:center; gap:12px;
    padding:14px 20px; border-bottom:1px solid #e2e8f0; margin-bottom:8px;
}
.chead-title { font-size:14px; font-weight:600; color:#0f172a; margin:0; }
.chead-sub   { font-size:11px; color:#64748b; margin:0; }
.status-pill {
    margin-left:auto; display:flex; align-items:center; gap:5px;
    background:#f0faf5; border:0.5px solid #a7dfc2; border-radius:20px;
    padding:3px 10px; font-size:10.5px; color:#1a7a4a; font-weight:500;
}
.status-dot { width:6px; height:6px; border-radius:50%; background:#22c55e; }

.msg-user { display:flex; justify-content:flex-end; margin-bottom:4px; }
.bubble-user {
    background:#1B4F8A; color:#fff;
    padding:10px 16px; border-radius:18px 18px 4px 18px;
    font-size:14px; line-height:1.7; max-width:72%;
}
.meta-user { font-size:10px; color:#94a3b8; text-align:right; margin:3px 0 16px 0; }
.meta-bot  { font-size:10px; color:#94a3b8; margin:3px 0 6px 0; }

/* Sources */
.src-header {
    font-size:11.5px; font-weight:500; color:#64748b;
    margin:10px 0 6px 0;
}
.src-grid { display:flex; flex-wrap:wrap; gap:7px; margin-bottom:14px; }
.src-card {
    display:flex; align-items:center; gap:8px;
    padding:7px 12px; border-radius:10px;
    background:#f8fafc; border:1px solid #e2e8f0;
    text-decoration:none;
    min-width:180px; max-width:280px; flex:1;
    transition:all 0.15s;
}
.src-card:hover { background:#eff6ff; border-color:#bfdbfe; }
.src-favicon { width:16px; height:16px; border-radius:3px; object-fit:contain; flex-shrink:0; }
.src-info { flex:1; overflow:hidden; min-width:0; }
.src-domain { font-size:10px; color:#94a3b8; display:block; }
.src-name {
    font-size:11.5px; font-weight:600; color:#0f172a;
    display:block; white-space:nowrap;
    overflow:hidden; text-overflow:ellipsis;
    text-transform:uppercase; letter-spacing:0.2px;
    line-height:1.4; margin-top:1px;
}

.msg-divider { border:none; border-top:1px solid #f1f5f9; margin:4px 0 14px 0; }
.footer-note { font-size:10px; color:#cbd5e1; text-align:center; margin-top:4px; }

/* Markdown answer styling */
.stMarkdown p  { font-size:14px; line-height:1.8; color:#1e293b; margin-bottom:8px; }
.stMarkdown li { font-size:14px; line-height:1.8; color:#1e293b; }
.stMarkdown strong { color:#0f172a; }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())[:8]

def now_str(): return time.strftime("%H:%M")

def call_chat(message):
    try:
        r = requests.post(
            f"{BACKEND_URL}/chat/complete",
            json={"bot_id": BOT_ID, "user_id": st.session_state.user_id, "message": message},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()
    except requests.Timeout:
        return {"content": "⚠️ Server xử lý quá lâu, vui lòng thử lại.", "sources": []}
    except requests.ConnectionError:
        return {"content": "⚠️ Không thể kết nối đến máy chủ, vui lòng thử lại.", "sources": []}
    except requests.HTTPError as e:
        detail = ""
        if e.response is not None:
            try:
                body = e.response.json()
                detail = body.get("detail", "") if isinstance(body, dict) else ""
            except ValueError:
                detail = ""
        return {
            "content": f"⚠️ Máy chủ không thể xử lý yêu cầu{': ' + detail if detail else ', vui lòng thử lại.'}",
            "sources": [],
        }
    except ValueError:
        return {"content": "⚠️ Máy chủ trả về dữ liệu không hợp lệ, vui lòng thử lại.", "sources": []}
    except Exception:
        return {"content": "⚠️ Đã xảy ra lỗi khi kết nối máy chủ, vui lòng thử lại.", "sources": []}

def get_domain(url):
    try: return urlparse(url).netloc.replace("www.", "")
    except (AttributeError, TypeError, ValueError): return ""

def get_favicon(url):
    try:
        domain = urlparse(url).netloc
        return f"https://www.google.com/s2/favicons?domain={domain}&sz=32"
    except (AttributeError, TypeError, ValueError): return ""

def clean_law_title(title):
    if not title: return "ĐIỀU LUẬT LIÊN QUAN"
    return title.replace("_", " ").strip().upper()

def dedup_sources(sources):
    """Bỏ trùng lặp theo URL, giữ source có rerank_score cao nhất."""
    seen_urls = {}
    for s in sources:
        url = s.get("url", "") or ""
        if url not in seen_urls:
            seen_urls[url] = s
        else:
            # Giữ cái có score cao hơn
            if s.get("rerank_score", 0) > seen_urls[url].get("rerank_score", 0):
                seen_urls[url] = s
    return list(seen_urls.values())

def clean_answer_to_markdown(text):
    """
    Chuyển [CĂN CỨ PHÁP LÝ]/[NỘI DUNG]/[KẾT LUẬN] sang markdown.
    """
    if not text: return ""
    text = re.sub(r'\[CĂN CỨ PHÁP LÝ\]\s*', '### ⚖️ Căn cứ pháp lý\n', text)
    text = re.sub(r'\[NỘI DUNG\]\s*',         '### 📄 Nội dung\n',        text)
    text = re.sub(r'\[KẾT LUẬN\]\s*',          '### ✅ Kết luận\n',        text)
    return text.strip()

def render_sources(sources):
    if not sources: return
    # Dedup trước khi render
    unique = dedup_sources(sources)
    st.markdown(f'<div class="src-header">Nguồn trích dẫn ({len(unique)})</div>', unsafe_allow_html=True)
    cards = '<div class="src-grid">'
    for s in unique:
        url    = s.get("url","") or "#"
        title  = clean_law_title(s.get("law_title",""))
        domain = get_domain(url) if url != "#" else ""
        fav    = get_favicon(url) if url != "#" else ""
        fav_html = f'<img class="src-favicon" src="{fav}" onerror="this.style.display=\'none\'">' if fav else ""
        tag_o = f'<a class="src-card" href="{url}" target="_blank" rel="noopener">' if url != "#" else '<div class="src-card">'
        tag_c = "</a>" if url != "#" else "</div>"
        cards += f"""
        {tag_o}
            {fav_html}
            <div class="src-info">
                <span class="src-domain">{domain}</span>
                <span class="src-name">{title}</span>
            </div>
        {tag_c}"""
    cards += "</div>"
    st.markdown(cards, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="padding:18px 16px 14px;border-bottom:1px solid rgba(255,255,255,0.08);
                display:flex;align-items:center;gap:10px;margin-bottom:6px">
        <div style="width:32px;height:32px;border-radius:8px;background:#1B4F8A;
                    display:flex;align-items:center;justify-content:center;font-size:15px">🏛️</div>
        <div>
            <div style="color:#fff;font-size:12px;font-weight:600;line-height:1.3">Hành chính công</div>
            <div style="color:rgba(255,255,255,0.35);font-size:10px">Dịch vụ công quốc gia</div>
        </div>
    </div>""", unsafe_allow_html=True)

    if st.button("✏️  Cuộc hội thoại mới"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("""<div style="padding:14px 14px 4px;font-size:10px;font-weight:600;
                color:rgba(255,255,255,0.3);letter-spacing:0.8px;text-transform:uppercase">
        Lịch sử</div>""", unsafe_allow_html=True)

    user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
    if user_msgs:
        for m in reversed(user_msgs[-8:]):
            preview = m["content"][:32] + ("…" if len(m["content"]) > 32 else "")
            st.markdown(f"""<div style="padding:7px 10px;border-radius:6px;margin-bottom:2px">
                <div style="font-size:12px;color:rgba(255,255,255,0.7);
                            white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{preview}</div>
                <div style="font-size:10px;color:rgba(255,255,255,0.25);margin-top:1px">{m.get('ts','')}</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:11px;color:rgba(255,255,255,0.2);padding:6px 10px;font-style:italic">Chưa có lịch sử</div>', unsafe_allow_html=True)

# Header
st.markdown("""
<div class="chead">
    <div>
        <p class="chead-title">Trợ lý hành chính công</p>
        <p class="chead-sub">Hỗ trợ tra cứu thủ tục &amp; văn bản pháp lý Việt Nam</p>
    </div>
    <div class="status-pill"><div class="status-dot"></div>Trực tuyến</div>
</div>""", unsafe_allow_html=True)

# Messages
if not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center;padding:60px 20px">
        <h3 style="font-size:15px;color:#64748b;font-weight:500;margin-bottom:6px">
            Xin chào! Tôi có thể giúp gì cho bạn?</h3>
        <p style="font-size:12px;color:#94a3b8">
            Đặt câu hỏi về thủ tục hành chính hoặc văn bản pháp lý Việt Nam</p>
    </div>""", unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            content = msg["content"].replace("<","&lt;").replace(">","&gt;")
            st.markdown(f'<div class="msg-user"><div class="bubble-user">{content}</div></div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="meta-user">{msg.get("ts","")}</div>', unsafe_allow_html=True)
        else:
            # Render markdown
            answer_md = clean_answer_to_markdown(msg.get("content",""))
            st.markdown(answer_md)
            # Sources (dedup)
            render_sources(msg.get("sources",[]))
            elapsed = msg.get("elapsed","")
            ts = msg.get("ts","")
            st.markdown(f'<div class="meta-bot">{ts}{" · ⏱ "+elapsed if elapsed else ""}</div>',
                        unsafe_allow_html=True)
            st.markdown('<hr class="msg-divider">', unsafe_allow_html=True)

# Input
user_input = st.chat_input("Nhập câu hỏi về thủ tục hành chính, pháp luật Việt Nam...")
if user_input and user_input.strip():
    question = user_input.strip()
    ts = now_str()
    st.session_state.messages.append({"role":"user","content":question,"ts":ts})
    with st.spinner("Đang tra cứu..."):
        t0 = time.time()
        result = call_chat(question)
        elapsed = f"{time.time()-t0:.1f}s"
    st.session_state.messages.append({
        "role":"assistant",
        "content": result.get("content",""),
        "sources": result.get("sources",[]),
        "elapsed": elapsed,
        "ts": now_str(),
    })
    st.rerun()

st.markdown('<div class="footer-note">Thông tin chỉ mang tính tham khảo · Vui lòng xác nhận với cơ quan có thẩm quyền</div>',
            unsafe_allow_html=True)
