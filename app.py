"""
Aplikasi Streamlit — Klasifikasi Berita Hoax
Long Short-Term Memory (LSTM) dengan Fitur IndoBERT

Struktur folder:
    app.py
    best_model.pth
    requirements.txt
"""

import html as _html
import re
import unicodedata
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

# =============================================================================
# Konfigurasi
# =============================================================================
BERT_NAME = "indobenchmark/indobert-base-p1"
MAX_LENGTH = 128
HIDDEN_DIM = 128
DROPOUT = 0.3
MODEL_PATH = Path(__file__).parent / "best_model.pth"
LABELS = {0: "VALID", 1: "HOAX"}

st.set_page_config(
    page_title="Deteksi Berita Hoax",
    page_icon="📰",
    layout="wide",
)


# =============================================================================
# Arsitektur model
# =============================================================================
class LSTMModel(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(768, hidden_dim, batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        x = h_n[-1]
        x = self.dropout(x)
        return self.fc(x)


# =============================================================================
# Preprocessing
# =============================================================================
BOILERPLATES = [
    # Kompas
    "kompas.com -", "kompas.com",
    "artikel ini telah tayang di",
    "artikel ini sudah tayang di",
    "saat artikel ini ditulis",
    "laporan wartawan",
    "laporan reporter",
    "penulis:", "editor:",
    "dikutip dari",
    # Detik
    "detikcom", "detik.com",
    "scroll to continue with content",
    "advertisement", "iklan",
    "baca juga", "simak juga", "simak video",
    # Antara
    "antara news", "antaranews.com",
    # TurnBackHoax
    "turnbackhoax.id", "turnbackhoax",
]

EMOJI_PATTERN = re.compile(
    r'[\U0001F300-\U0001F5FF'
    r'\U0001F600-\U0001F64F'
    r'\U0001F680-\U0001F6FF'
    r'\U0001F700-\U0001F77F'
    r'\U0001F780-\U0001F7FF'
    r'\U0001F800-\U0001F8FF'
    r'\U0001F900-\U0001F9FF'
    r'\U0001FA00-\U0001FAFF'
    r'☀-⛿'
    r'✀-➿]+'
)


def clean_text(text: str) -> str:
    # === 1. Normalisasi unicode ===
    t = unicodedata.normalize("NFKC", str(text))
    t = t.replace("\xa0", " ")
    t = t.replace("–", "-")   # en-dash
    t = t.replace("—", "-")   # em-dash
    t = t.lower()

    # === 2. Hapus URL & email ===
    t = re.sub(r'http\S+|www\.\S+', ' ', t)
    t = re.sub(r'\S+@\S+', ' ', t)

    # === 3. Boilerplate lintas portal ===
    for bp in BOILERPLATES:
        t = t.replace(bp, " ")

    # === 4. Pola pembuka khas Antara / portal berita ===
    t = re.sub(r'^[a-z\s]+\s*\(antara\)\s*-\s*', ' ', t)
    t = re.sub(r'^[a-z]+,\s*kompas\.com\s*-\s*', ' ', t)
    t = re.sub(r'^[a-z\s]+-\s+', ' ', t)

    # === 5. Hapus kalimat ajakan baca/simak ===
    t = re.sub(
        r'\b(baca juga|lihat juga|simak juga|simak video)\b.*?(?=\.|$)',
        ' ',
        t
    )

    # === 6. Bersihkan "(antara)" di tengah kalimat ===
    t = t.replace("(antara)", " ")

    # === 7. Hapus emoji ===
    t = EMOJI_PATTERN.sub(' ', t)

    # === 8. Hapus simbol dan tanda baca, kecuali titik dan koma ===
    t = re.sub(r'[^\w\s.,]', ' ', t)

    # === 9. Hapus underscore ===
    t = t.replace('_', ' ')

    # === 10. Rapikan spasi ===
    t = re.sub(r'\s+', ' ', t).strip()
    return t


# =============================================================================
# Load model (sekali saja, di-cache)
# =============================================================================
@st.cache_resource(show_spinner="Memuat IndoBERT dan model LSTM...")
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = BertTokenizer.from_pretrained(BERT_NAME)

    bert = BertModel.from_pretrained(BERT_NAME)
    bert.to(device)
    bert.eval()

    lstm = LSTMModel(hidden_dim=HIDDEN_DIM, dropout=DROPOUT)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    lstm.load_state_dict(state_dict)
    lstm.to(device)
    lstm.eval()

    return tokenizer, bert, lstm, device


@torch.no_grad()
def predict(text_clean: str):
    tokenizer, bert, lstm, device = load_models()

    # Tokenisasi: padding ke max_length seperti saat training,
    # karena LSTM dilatih membaca seluruh 128 posisi (termasuk [PAD]).
    enc = tokenizer(
        [text_clean],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # Ekstraksi fitur IndoBERT: last_hidden_state -> (1, 128, 768)
    embedding = bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    # Klasifikasi LSTM -> logits (1, 2) -> probabilitas softmax
    logits = lstm(embedding.float())
    probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

    n_tokens = int(attention_mask.sum().item())
    return probs, n_tokens


# =============================================================================
# Tampilan Tab Arsitektur (HTML + CSS)
# =============================================================================
PIPELINE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

.pl { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; color: #CBD5E1; }
.pl * { box-sizing: border-box; }
.pl-mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }

/* ---------- Hero ---------- */
.pl-hero {
  position: relative; overflow: hidden;
  border: 1px solid #1E293B; border-radius: 18px;
  padding: 28px 30px; margin-bottom: 34px;
  background:
    radial-gradient(600px 200px at 0% 0%, rgba(59,130,246,.18), transparent 60%),
    radial-gradient(500px 220px at 100% 100%, rgba(16,185,129,.14), transparent 60%),
    #0D1424;
}
.pl-hero h2 { margin: 6px 0 6px; font-size: 26px; font-weight: 800; color: #F1F5F9; letter-spacing: -.02em; }
.pl-hero p  { margin: 0; color: #94A3B8; font-size: 14px; max-width: 720px; line-height: 1.6; }
.pl-eyebrow { font-size: 11px; letter-spacing: .28em; color: #64748B; text-transform: uppercase; }
.pl-kpis { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 18px; }
.pl-kpi {
  border: 1px solid #1E293B; background: rgba(15,23,42,.7); border-radius: 12px;
  padding: 10px 14px; min-width: 150px;
}
.pl-kpi b { display: block; font-size: 20px; color: #F8FAFC; font-weight: 700; }
.pl-kpi span { font-size: 12px; color: #64748B; }

/* ---------- Section header ---------- */
.pl-head { display: flex; align-items: center; gap: 14px; margin: 0 0 22px; }
.pl-head span { font-size: 11px; letter-spacing: .3em; color: #64748B; white-space: nowrap; }
.pl-head i { flex: 1; height: 1px; background: linear-gradient(90deg, #1E293B, transparent); }

/* ---------- Timeline ---------- */
.pl-step { display: grid; grid-template-columns: 132px 28px minmax(0,1fr); column-gap: 14px; }
.pl-left { text-align: right; padding-top: 12px; }
.pl-num { display: block; font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #475569; margin-bottom: 4px; }
.pl-title { font-weight: 700; font-size: 14px; line-height: 1.35; color: var(--c); }
.pl-rail { position: relative; }
.pl-rail::before {
  content: ""; position: absolute; left: 50%; top: 0; bottom: 0; width: 2px;
  transform: translateX(-50%);
  background: linear-gradient(180deg, var(--c), var(--n));
  opacity: .55;
}
.pl-step.last .pl-rail::before { bottom: auto; height: 30px; }
.pl-dot {
  position: absolute; top: 16px; left: 50%; transform: translateX(-50%);
  width: 14px; height: 14px; border-radius: 50%;
  background: var(--c); border: 3px solid #0B1120;
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--c) 30%, transparent), 0 0 18px var(--c);
}
.pl-body { padding-bottom: 30px; min-width: 0; }
.pl-mtitle { display: none; }

/* ---------- Card ---------- */
.pl-card {
  position: relative; background: #0F1729; border: 1px solid #1E293B;
  border-radius: 14px; padding: 18px 20px; overflow: hidden;
}
.pl-card::before {
  content: ""; position: absolute; inset: 0 0 auto 0; height: 2px;
  background: linear-gradient(90deg, var(--c), color-mix(in srgb, var(--c) 20%, transparent));
}
.pl-card + .pl-card { margin-top: 12px; }
.pl-card h4 { margin: 0 0 4px; font-size: 15px; font-weight: 700; color: #F1F5F9; }
.pl-card .sub { margin: 0 0 14px; font-size: 13px; color: #8291A7; line-height: 1.55; }
.pl-label { font-size: 11px; letter-spacing: .14em; text-transform: uppercase; color: #64748B; margin: 14px 0 8px; }

.pl-tag {
  display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 11px;
  padding: 3px 8px; border-radius: 6px; margin: 2px 4px 2px 0;
  color: var(--c); background: color-mix(in srgb, var(--c) 12%, transparent);
  border: 1px solid color-mix(in srgb, var(--c) 25%, transparent);
}

/* ---------- Stats ---------- */
.pl-stats {
  display: flex; flex-wrap: wrap; align-items: center; gap: 0;
  border: 1px solid #1E293B; border-radius: 12px; padding: 14px 6px; background: #0B1222;
}
.pl-stat { padding: 2px 18px; border-right: 1px solid #1E293B; }
.pl-stat b { display: block; font-family: 'JetBrains Mono', monospace; font-size: 20px; color: #F8FAFC; }
.pl-stat span { font-size: 12px; color: #64748B; }
.pl-split { flex: 1; min-width: 220px; padding: 4px 18px; }
.pl-bar { display: flex; height: 8px; border-radius: 99px; overflow: hidden; background: #1E293B; }
.pl-legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 8px; font-size: 12px; color: #8291A7; }
.pl-legend i { display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }

.pl-sources { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.pl-src { border: 1px solid #1E293B; border-radius: 10px; padding: 10px 12px; background: #0B1222; }
.pl-src .t { display: flex; justify-content: space-between; font-size: 13px; color: #E2E8F0; font-weight: 600; }
.pl-src .t em { font-style: normal; font-size: 11px; padding: 1px 7px; border-radius: 99px; }
.pl-src .n { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #8291A7; margin: 4px 0 6px; }
.pl-src .m { height: 4px; border-radius: 99px; background: #1E293B; overflow: hidden; }
.pl-src .m div { height: 100%; border-radius: 99px; }

/* ---------- Mini step grid ---------- */
.pl-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
.pl-mini {
  border: 1px solid #1E293B; border-radius: 12px; padding: 13px 14px 12px; background: #0F1729;
  position: relative; overflow: hidden; transition: border-color .2s, transform .2s;
}
.pl-mini:hover { border-color: color-mix(in srgb, var(--c) 55%, #1E293B); transform: translateY(-2px); }
.pl-mini::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 2px; background: var(--c); opacity: .8; }
.pl-mini h5 { margin: 0 0 5px; font-size: 13px; font-weight: 700; color: #F1F5F9; }
.pl-mini p  { margin: 0 0 10px; font-size: 12px; color: #8291A7; line-height: 1.5; min-height: 36px; }

/* ---------- Before / after ---------- */
.pl-ba { display: grid; grid-template-columns: minmax(0,1fr) 34px minmax(0,1fr); gap: 8px; align-items: stretch; margin-top: 12px; }
.pl-ba .box {
  border: 1px dashed #263248; border-radius: 10px; padding: 12px 14px; background: #0B1222;
  font-family: 'JetBrains Mono', monospace; font-size: 12px; line-height: 1.6; color: #CBD5E1; word-break: break-word;
}
.pl-ba .box small { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 10.5px; letter-spacing: .14em; text-transform: uppercase; color: #64748B; margin-bottom: 6px; }
.pl-ba .arrow { display: flex; align-items: center; justify-content: center; color: var(--c); font-size: 18px; }

/* ---------- Layer flow ---------- */
.pl-flow { display: flex; flex-wrap: wrap; align-items: stretch; gap: 6px; }
.pl-layer {
  flex: 1 1 110px; border: 1px solid #1E293B; border-radius: 12px; padding: 12px 12px 10px; background: #0B1222;
  text-align: center; position: relative;
}
.pl-layer.hl { border-color: color-mix(in srgb, var(--c) 60%, transparent); background: color-mix(in srgb, var(--c) 9%, #0B1222); }
.pl-layer h6 { margin: 0 0 4px; font-size: 13px; color: #F1F5F9; font-weight: 700; }
.pl-layer .shape { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--c); }
.pl-layer .prm { font-size: 11px; color: #64748B; margin-top: 4px; }
.pl-arr { display: flex; align-items: center; color: #334155; font-size: 16px; }
.pl-sgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
.pl-sbox { border: 1px solid #1E293B; border-radius: 10px; padding: 11px 13px; background: #0B1222; }
.pl-sbox span { display: block; font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: #64748B; margin-bottom: 4px; }
.pl-sbox b { font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 500; color: var(--c); }
.pl-two { display: grid; grid-template-columns: minmax(0,1.25fr) minmax(0,1fr); gap: 16px; align-items: start; }

/* ---------- Grid search ---------- */
.pl-hp { display: grid; grid-template-columns: 120px 1fr; gap: 8px 14px; align-items: center; }
.pl-hp dt { font-size: 13px; color: #94A3B8; }
.pl-hp dd { margin: 0; display: flex; gap: 6px; flex-wrap: wrap; }
.pl-opt {
  font-family: 'JetBrains Mono', monospace; font-size: 12px; padding: 4px 11px; border-radius: 7px;
  border: 1px solid #1E293B; color: #64748B; background: #0B1222;
}
.pl-opt.best { color: #fff; border-color: var(--c); background: color-mix(in srgb, var(--c) 28%, #0B1222); box-shadow: 0 0 12px color-mix(in srgb, var(--c) 35%, transparent); }
.pl-duo { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 14px; }
.pl-res { border: 1px solid #1E293B; border-radius: 12px; padding: 12px 14px; background: #0B1222; }
.pl-res .k { font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: #64748B; }
.pl-res b { display: block; font-family: 'JetBrains Mono', monospace; font-size: 22px; margin: 4px 0 2px; }
.pl-res span { font-size: 12px; color: #8291A7; }

/* ---------- Evaluation ---------- */
.pl-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; }
.pl-metric { border: 1px solid #1E293B; border-radius: 12px; padding: 12px 14px; background: #0B1222; }
.pl-metric b { display: block; font-family: 'JetBrains Mono', monospace; font-size: 22px; color: #F8FAFC; }
.pl-metric span { font-size: 12px; color: #64748B; }
.pl-metric .m { height: 4px; border-radius: 99px; background: #1E293B; margin-top: 8px; overflow: hidden; }
.pl-metric .m div { height: 100%; background: var(--c); }
.pl-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.pl-table th { text-align: left; font-weight: 600; color: #64748B; font-size: 11.5px; letter-spacing: .08em; text-transform: uppercase; padding: 8px 10px; border-bottom: 1px solid #1E293B; }
.pl-table td { padding: 9px 10px; border-bottom: 1px solid #141E33; color: #E2E8F0; font-family: 'JetBrains Mono', monospace; font-size: 12.5px; }
.pl-table td:first-child { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 600; }
.pl-cm { display: grid; grid-template-columns: 70px 1fr 1fr; gap: 6px; font-size: 12px; }
.pl-cm .h { color: #64748B; display: flex; align-items: center; justify-content: center; font-size: 11px; letter-spacing: .06em; }
.pl-cm .c { border-radius: 10px; padding: 14px 8px; text-align: center; font-family: 'JetBrains Mono', monospace; font-size: 18px; color: #F8FAFC; }
.pl-cm .c small { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 10.5px; color: rgba(255,255,255,.6); margin-top: 2px; }

/* ---------- Output ---------- */
.pl-out { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.pl-cls { border-radius: 14px; padding: 18px; border: 1px solid; }
.pl-cls b { display: block; font-size: 20px; font-weight: 800; letter-spacing: .04em; }
.pl-cls span { font-size: 12.5px; color: #94A3B8; }
.pl-cls.v { border-color: rgba(16,185,129,.35); background: linear-gradient(135deg, rgba(16,185,129,.14), rgba(16,185,129,.02)); }
.pl-cls.v b { color: #34D399; }
.pl-cls.h { border-color: rgba(244,63,94,.35); background: linear-gradient(135deg, rgba(244,63,94,.14), rgba(244,63,94,.02)); }
.pl-cls.h b { color: #FB7185; }

/* ---------- Responsive ---------- */
@media (max-width: 760px) {
  .pl-step { grid-template-columns: 22px minmax(0,1fr); column-gap: 10px; }
  .pl-left { display: none; }
  .pl-mtitle { display: block; font-weight: 700; font-size: 13px; color: var(--c); margin-bottom: 8px; }
  .pl-two, .pl-ba, .pl-duo, .pl-out { grid-template-columns: 1fr; }
  .pl-ba .arrow { transform: rotate(90deg); }
  .pl-stat { border-right: none; }
}
</style>
"""

STEP_COLORS = ["#3B82F6", "#06B6D4", "#8B5CF6", "#F59E0B", "#10B981", "#EC4899", "#F43F5E", "#6366F1"]


def _step(i: int, title: str, body: str, total: int) -> str:
    c = STEP_COLORS[i]
    n = STEP_COLORS[i + 1] if i + 1 < total else c
    last = " last" if i == total - 1 else ""
    return f"""
<div class="pl-step{last}" style="--c:{c};--n:{n}">
  <div class="pl-left"><span class="pl-num">{i + 1:02d}</span><span class="pl-title">{title}</span></div>
  <div class="pl-rail"><span class="pl-dot"></span></div>
  <div class="pl-body"><div class="pl-mtitle">{i + 1:02d} · {title}</div>{body}</div>
</div>"""


def _fmt(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def build_arsitektur_html() -> str:
    # ---------------- 01. Data ----------------
    sources = [
        ("Antara News", 4066, "Valid", "#3B82F6"),
        ("Detik", 3576, "Valid", "#3B82F6"),
        ("Kompas", 4499, "Valid", "#3B82F6"),
        ("TurnBackHoax", 11816, "Hoax", "#F43F5E"),
    ]
    mx = max(s[1] for s in sources)
    src_html = "".join(
        f"""<div class="pl-src"><div class="t">{name}<em style="color:{col};background:{col}22">{kat}</em></div>
        <div class="n">{_fmt(n)} berita</div><div class="m"><div style="width:{n / mx * 100:.1f}%;background:{col}"></div></div></div>"""
        for name, n, kat, col in sources
    )
    s1 = f"""
<div class="pl-card">
  <h4>Dataset Berita Berbahasa Indonesia</h4>
  <p class="sub">Gabungan empat sumber: Antara News, Detik, dan Kompas sebagai berita valid, serta TurnBackHoax sebagai berita hoax.</p>
  <div class="pl-stats">
    <div class="pl-stat"><b>23.918</b><span>Total Berita</span></div>
    <div class="pl-stat"><b style="color:#FB7185">11.777</b><span>Hoax</span></div>
    <div class="pl-stat"><b style="color:#60A5FA">12.141</b><span>Valid</span></div>
    <div class="pl-split">
      <div class="pl-bar">
        <div style="width:70%;background:#3B82F6"></div>
        <div style="width:15%;background:#8B5CF6"></div>
        <div style="width:15%;background:#06B6D4"></div>
      </div>
      <div class="pl-legend">
        <span><i style="background:#3B82F6"></i>Training 70% · 16.742</span>
        <span><i style="background:#8B5CF6"></i>Validasi 15% · 3.588</span>
        <span><i style="background:#06B6D4"></i>Testing 15% · 3.588</span>
      </div>
    </div>
  </div>
  <div class="pl-label">Jumlah per sumber (sebelum hapus duplikat)</div>
  <div class="pl-sources">{src_html}</div>
  <div style="margin-top:12px">
    <span class="pl-tag">Atribut: clean_text, label</span>
    <span class="pl-tag">0 = valid · 1 = hoax</span>
    <span class="pl-tag">39 duplikat dihapus</span>
    <span class="pl-tag">split stratified</span>
  </div>
</div>"""

    # ---------------- 02. Preprocessing ----------------
    prep_steps = [
        ("Normalisasi Unicode", "NFKC, ganti spasi khusus & dash, lalu huruf kecil"),
        ("URL & Email", "Hapus tautan http/www dan alamat email"),
        ("Boilerplate Portal", "Hapus teks khas portal: kompas.com, detikcom, iklan"),
        ("Pola Pembuka", "Hapus awalan seperti “jakarta (antara) -”"),
        ("Kalimat Ajakan", "Hapus “baca juga”, “simak video”, dsb."),
        ("Tag (antara)", "Hapus “(antara)” di tengah kalimat"),
        ("Emoji", "Hapus karakter emoji dan simbol bergambar"),
        ("Tanda Baca", "Hapus simbol kecuali titik dan koma"),
        ("Underscore", "Ganti “_” menjadi spasi"),
        ("Whitespace", "Rapikan spasi berlebih di awal, tengah, akhir"),
    ]
    mini = "".join(
        f"""<div class="pl-mini"><h5>{t}</h5><p>{d}</p><span class="pl-tag">Step {k}</span></div>"""
        for k, (t, d) in enumerate(prep_steps, 1)
    )
    contoh = ("JAKARTA (ANTARA) - Presiden meresmikan Jalan Tol baru 🚗🎉 hari ini! "
              "Info lengkap: https://antaranews.com/berita/123 #infrastruktur")
    hasil = clean_text(contoh)
    s2 = f"""
<div class="pl-grid">{mini}</div>
<div class="pl-ba">
  <div class="box"><small>Sebelum</small>{_html.escape(contoh)}</div>
  <div class="arrow">➜</div>
  <div class="box"><small>Sesudah</small>{_html.escape(hasil)}</div>
</div>"""

    # ---------------- 03. Tokenisasi ----------------
    tok_flow = '<div class="pl-arr">›</div>'.join(
        f'<div class="pl-layer{" hl" if hl else ""}"><h6>{n}</h6><div class="shape">{s}</div><div class="prm">{p}</div></div>'
        for n, s, p, hl in [
            ("Teks bersih", "string", "hasil preprocessing", False),
            ("WordPiece", "[CLS] … [SEP]", "pecah jadi sub-kata", True),
            ("input_ids", "(1, 128)", "ID token di vocab", False),
            ("attention_mask", "(1, 128)", "1 = token, 0 = [PAD]", False),
        ]
    )
    s3 = f"""
<div class="pl-card">
  <h4>BertTokenizer · indobert-base-p1</h4>
  <p class="sub">Teks dipecah menjadi token WordPiece dan diubah menjadi ID. Setiap teks dibuat tepat 128 token:
  teks panjang dipotong, teks pendek ditambah <span class="pl-mono">[PAD]</span>.</p>
  <div class="pl-flow">{tok_flow}</div>
  <div style="margin-top:12px">
    <span class="pl-tag">max_length = 128</span><span class="pl-tag">padding = max_length</span><span class="pl-tag">truncation = True</span>
  </div>
</div>"""

    # ---------------- 04. IndoBERT ----------------
    specs = [
        ("Model", "indobert-base-p1"),
        ("Encoder", "12 layer Transformer"),
        ("Hidden size", "768"),
        ("Status", "dibekukan (frozen)"),
        ("Output", "(1, 128, 768)"),
    ]
    spec_html = "".join(f'<div class="pl-sbox"><span>{k}</span><b>{v}</b></div>' for k, v in specs)
    s4 = f"""
<div class="pl-card">
  <h4>Ekstraksi Fitur dengan IndoBERT</h4>
  <p class="sub">IndoBERT hanya dipakai sebagai pengekstrak fitur: bobotnya dibekukan dan tidak ikut dilatih.
  Yang diambil adalah <span class="pl-mono">last_hidden_state</span>, yaitu vektor 768 dimensi untuk setiap token,
  sehingga satu berita menjadi matriks 128 × 768.</p>
  <div class="pl-sgrid">{spec_html}</div>
</div>"""

    # ---------------- 05. LSTM ----------------
    layers = [
        ("Input", "(1, 128, 768)", "embedding IndoBERT", False),
        ("LSTM", "128 unit", "1 layer, satu arah", True),
        ("h_n terakhir", "(1, 128)", "ringkasan teks", False),
        ("Dropout", "p = 0.3", "regularisasi", False),
        ("Dense", "128 → 2", "fully connected", True),
        ("Softmax", "(1, 2)", "probabilitas", False),
    ]
    flow = '<div class="pl-arr">›</div>'.join(
        f'<div class="pl-layer{" hl" if hl else ""}"><h6>{n}</h6><div class="shape">{s}</div><div class="prm">{p}</div></div>'
        for n, s, p, hl in layers
    )
    s5 = f"""
<div class="pl-card">
  <h4>Long Short-Term Memory</h4>
  <p class="sub">Matriks 128 × 768 dibaca token demi token oleh LSTM satu arah dengan 1 layer.
  Hidden state di langkah terakhir (<span class="pl-mono">h_n</span>) dipakai sebagai ringkasan seluruh teks, lalu diklasifikasikan.</p>
  <div class="pl-flow">{flow}</div>
</div>"""

    # ---------------- 06. Grid search ----------------
    hp = [
        ("Epoch", ["5", "10", "15"], "15"),
        ("Learning rate", ["1e-5", "2e-5", "5e-5"], "5e-5"),
        ("Batch size", ["16", "32", "64"], "64"),
        ("Dropout", ["0.1", "0.3", "0.5"], "0.3"),
        ("Unit LSTM", ["32", "64", "128"], "128"),
    ]
    def _opts(opts, best):
        return "".join(
            '<span class="pl-opt best">' + o + "</span>" if o == best else '<span class="pl-opt">' + o + "</span>"
            for o in opts
        )

    hp_html = "".join(f"<dt>{name}</dt><dd>{_opts(opts, best)}</dd>" for name, opts, best in hp)
    s6 = f"""
<div class="pl-card">
  <h4>Grid Search Hyperparameter</h4>
  <p class="sub">Lima hyperparameter dengan tiga nilai masing-masing (3⁵ = 243 kombinasi). Model terbaik dipilih
  berdasarkan F1-score pada data validasi. Kotak menyala adalah kombinasi terbaik.</p>
  <dl class="pl-hp">{hp_html}</dl>
  <div style="margin-top:12px"><span class="pl-tag">Optimizer: Adam</span><span class="pl-tag">Loss: CrossEntropyLoss</span><span class="pl-tag">243 eksperimen</span></div>
  <div class="pl-duo">
    <div class="pl-res"><div class="k">Terbaik · eksperimen #240</div><b style="color:#34D399">0.9861</b><span>F1-score validasi</span></div>
    <div class="pl-res"><div class="k">Terburuk · eksperimen #25</div><b style="color:#FB7185">0.8275</b><span>F1-score validasi</span></div>
  </div>
</div>"""

    # ---------------- 07. Evaluasi ----------------
    metrics = [("Accuracy", 0.9836), ("Precision", 0.9835), ("Recall", 0.9836), ("F1-score", 0.9836)]
    met_html = "".join(
        f'<div class="pl-metric"><b>{f"{v * 100:.2f}".replace(".", ",")}%</b><span>{k}{" (macro)" if k != "Accuracy" else ""}</span>'
        f'<div class="m"><div style="width:{v * 100:.1f}%"></div></div></div>'
        for k, v in metrics
    )
    # Confusion matrix: dihitung dari support & recall pada classification report
    # VALID: 1822 × 0.9830 = 1791 benar ; HOAX: 1766 × 0.9841 = 1738 benar
    s7 = f"""
<div class="pl-card">
  <h4>Evaluasi pada Data Uji</h4>
  <p class="sub">Model terbaik diuji pada 3.588 berita yang tidak dipakai saat pelatihan maupun pemilihan model.</p>
  <div class="pl-metrics">{met_html}</div>
  <div class="pl-two" style="margin-top:16px">
    <div>
      <table class="pl-table">
        <tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
        <tr><td style="color:#60A5FA">VALID</td><td>0.9846</td><td>0.9830</td><td>0.9838</td><td>1.822</td></tr>
        <tr><td style="color:#FB7185">HOAX</td><td>0.9825</td><td>0.9841</td><td>0.9833</td><td>1.766</td></tr>
        <tr><td>Macro avg</td><td>0.9835</td><td>0.9836</td><td>0.9836</td><td>3.588</td></tr>
      </table>
    </div>
    <div>
      <div class="pl-cm">
        <div></div><div class="h">Prediksi VALID</div><div class="h">Prediksi HOAX</div>
        <div class="h">Aktual VALID</div>
        <div class="c" style="background:rgba(59,130,246,.55)">1.791<small>benar</small></div>
        <div class="c" style="background:rgba(244,63,94,.18)">31<small>salah</small></div>
        <div class="h">Aktual HOAX</div>
        <div class="c" style="background:rgba(244,63,94,.18)">28<small>salah</small></div>
        <div class="c" style="background:rgba(59,130,246,.55)">1.738<small>benar</small></div>
      </div>
    </div>
  </div>
</div>"""

    # ---------------- 08. Output ----------------
    s8 = """
<div class="pl-out">
  <div class="pl-cls v"><b>VALID · 0</b><span>Probabilitas kelas valid lebih tinggi dari hoax</span></div>
  <div class="pl-cls h"><b>HOAX · 1</b><span>Probabilitas kelas hoax lebih tinggi dari valid</span></div>
</div>"""

    sections = [
        ("Pengumpulan Data", s1),
        ("Preprocessing Teks", s2),
        ("Tokenisasi", s3),
        ("Ekstraksi Fitur IndoBERT", s4),
        ("Model LSTM", s5),
        ("Pelatihan &amp; Grid Search", s6),
        ("Evaluasi Model", s7),
        ("Hasil Klasifikasi", s8),
    ]
    steps = "".join(_step(i, t, b, len(sections)) for i, (t, b) in enumerate(sections))

    hero = """
<div class="pl-hero">
  <div class="pl-eyebrow">Arsitektur Model</div>
  <h2>IndoBERT + LSTM untuk Deteksi Berita Hoax</h2>
  <p>IndoBERT mengubah setiap token menjadi vektor bermakna, lalu LSTM membaca urutan vektor tersebut
  untuk memutuskan apakah sebuah berita tergolong valid atau hoax.</p>
  <div class="pl-kpis">
    <div class="pl-kpi"><b>98,36%</b><span>Akurasi data uji</span></div>
    <div class="pl-kpi"><b>0.9836</b><span>F1-score (macro)</span></div>
    <div class="pl-kpi"><b>243</b><span>Eksperimen grid search</span></div>
    <div class="pl-kpi"><b>23.918</b><span>Berita</span></div>
  </div>
</div>"""

    return f"""{PIPELINE_CSS}
<div class="pl">
  {hero}
  <div class="pl-head"><span>PIPELINE SISTEM</span><i></i></div>
  {steps}
</div>"""


# =============================================================================
# UI
# =============================================================================
APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

.stApp {
  background:
    radial-gradient(900px 380px at 10% -10%, rgba(59,130,246,.12), transparent 60%),
    radial-gradient(700px 320px at 100% 0%, rgba(99,102,241,.10), transparent 60%),
    #0B1120;
}
.stApp, .stApp p, .stApp label, .stApp textarea, .stApp button { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
header[data-testid="stHeader"] { background: transparent; }

/* Tabs */
[data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #1E293B; }
[data-baseweb="tab"] { height: 44px; padding: 0 16px; border-radius: 10px 10px 0 0; }
[data-baseweb="tab"] p { font-size: 14px; font-weight: 600; color: #94A3B8; }
[data-baseweb="tab"][aria-selected="true"] p { color: #F1F5F9; }
[data-baseweb="tab"][aria-selected="true"] { background: rgba(59,130,246,.08); }
[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #3B82F6, #6366F1) !important; height: 2px; }
[data-baseweb="tab-border"] { display: none; }

/* Text area */
[data-testid="stTextArea"] [data-baseweb="textarea"] {
  border-radius: 14px; border: 1px solid #1E293B !important; background: #0F1729 !important;
  transition: border-color .2s, box-shadow .2s;
}
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {
  border-color: #3B82F6 !important; box-shadow: 0 0 0 4px rgba(59,130,246,.15);
}
[data-testid="stTextArea"] textarea {
  background: transparent !important; color: #E2E8F0 !important;
  font-size: 15px !important; line-height: 1.75 !important; padding: 16px 18px !important;
}
[data-testid="stTextArea"] textarea::placeholder { color: #475569 !important; }

/* Primary button */
.stButton button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #3B82F6, #6366F1) !important; border: none !important;
  border-radius: 12px !important; min-height: 50px; color: #fff !important;
  box-shadow: 0 8px 24px -8px rgba(79,70,229,.65); transition: transform .15s, box-shadow .15s, filter .15s;
}
.stButton button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { font-weight: 700 !important; font-size: 15px !important; }
.stButton button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  transform: translateY(-1px); filter: brightness(1.08); box-shadow: 0 12px 28px -8px rgba(79,70,229,.8);
}

/* Header */
.ap-head { display: flex; align-items: center; gap: 16px; padding: 6px 0 18px; font-family: 'Plus Jakarta Sans', sans-serif; }
.ap-logo {
  width: 52px; height: 52px; border-radius: 14px; flex: none; display: grid; place-items: center; font-size: 26px;
  background: linear-gradient(135deg, rgba(59,130,246,.25), rgba(99,102,241,.25)); border: 1px solid rgba(99,102,241,.35);
}
.ap-head h1 { margin: 0; padding: 0; font-size: 26px; font-weight: 800; color: #F8FAFC; letter-spacing: -.02em; }
.ap-head p { margin: 2px 0 0; color: #8291A7; font-size: 14px; }
.ap-pill {
  margin-left: auto; font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #93C5FD;
  border: 1px solid rgba(59,130,246,.35); background: rgba(59,130,246,.1); padding: 6px 12px; border-radius: 99px; white-space: nowrap;
}

/* Section label */
.ap-sec { font-family: 'Plus Jakarta Sans', sans-serif; margin: 10px 0 10px; }
.ap-sec small { display: block; font-size: 11px; letter-spacing: .26em; color: #64748B; text-transform: uppercase; }
.ap-sec b { display: block; font-size: 18px; color: #F1F5F9; margin-top: 4px; }
.ap-tips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 2px; font-family: 'Plus Jakarta Sans', sans-serif; }
.ap-tips span { font-size: 12px; color: #8291A7; border: 1px solid #1E293B; background: #0F1729; padding: 5px 10px; border-radius: 99px; }

/* Placeholder */
.rs-empty {
  font-family: 'Plus Jakarta Sans', sans-serif; text-align: center; border: 1px dashed #263248; border-radius: 18px;
  padding: 34px 24px; background: rgba(15,23,41,.6);
}
.rs-empty .ic { width: 64px; height: 64px; margin: 0 auto 14px; border-radius: 50%; display: grid; place-items: center; font-size: 28px;
  background: rgba(59,130,246,.1); border: 1px solid rgba(59,130,246,.25); }
.rs-empty h4 { margin: 0 0 6px; color: #E2E8F0; font-size: 16px; }
.rs-empty p { margin: 0 auto; color: #64748B; font-size: 13px; max-width: 300px; line-height: 1.6; }
.rs-steps { display: flex; justify-content: center; align-items: center; gap: 8px; margin-top: 20px; flex-wrap: wrap; }
.rs-steps span { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #94A3B8; border: 1px solid #1E293B; background: #0B1222; padding: 5px 10px; border-radius: 8px; }
.rs-steps i { color: #334155; font-style: normal; }

/* Result card */
.rs-card {
  font-family: 'Plus Jakarta Sans', sans-serif; position: relative; overflow: hidden;
  border: 1px solid color-mix(in srgb, var(--c) 35%, #1E293B); border-radius: 18px; padding: 24px;
  background:
    radial-gradient(420px 200px at 0% 0%, color-mix(in srgb, var(--c) 18%, transparent), transparent 70%),
    #0F1729;
  animation: rs-in .45s ease-out;
}
@keyframes rs-in { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.rs-top { display: flex; align-items: center; gap: 20px; }
.rs-ring { width: 118px; height: 118px; border-radius: 50%; flex: none; display: grid; place-items: center; }
.rs-ring > div { width: 96px; height: 96px; border-radius: 50%; background: #0F1729; display: grid; place-content: center; text-align: center; }
.rs-ring b { font-family: 'JetBrains Mono', monospace; font-size: 20px; color: #F8FAFC; }
.rs-ring span { font-size: 11px; color: #64748B; }
.rs-eyebrow { font-size: 11px; letter-spacing: .26em; color: #64748B; text-transform: uppercase; }
.rs-verdict { font-size: 26px; font-weight: 800; color: var(--c); margin: 4px 0 6px; letter-spacing: -.01em; }
.rs-top p { margin: 0; color: #94A3B8; font-size: 13.5px; line-height: 1.6; }
.rs-bars { margin-top: 22px; display: grid; gap: 14px; }
.rs-row .lbl { display: flex; justify-content: space-between; font-size: 13px; color: #CBD5E1; margin-bottom: 6px; font-weight: 600; }
.rs-row .lbl b { font-family: 'JetBrains Mono', monospace; font-weight: 500; }
.rs-row .bar { height: 10px; border-radius: 99px; background: #1E293B; overflow: hidden; }
.rs-row .bar div { height: 100%; border-radius: 99px; animation: rs-grow .8s ease-out; transform-origin: left; }
@keyframes rs-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.rs-info { margin-top: 16px; display: grid; gap: 8px; }
.rs-info div { font-size: 12.5px; color: #CBD5E1; border-radius: 10px; padding: 9px 12px; background: rgba(245,158,11,.08); border: 1px solid rgba(245,158,11,.25); }
.rs-foot { margin-top: 18px; padding-top: 14px; border-top: 1px solid #1E293B; font-size: 12px; color: #64748B; line-height: 1.6; }
.rs-stale { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 12.5px; color: #93C5FD; margin-bottom: 10px;
  padding: 8px 12px; border-radius: 10px; border: 1px solid rgba(59,130,246,.3); background: rgba(59,130,246,.08); }

@media (max-width: 640px) {
  .ap-pill { display: none; }
  .rs-top { flex-direction: column; text-align: center; }
}
</style>
"""

HEADER_HTML = """
<div class="ap-head">
  <div class="ap-logo">📰</div>
  <div>
    <h1>Deteksi Berita Hoax</h1>
    <p>Klasifikasi Berita Hoax Menggunakan LSTM dengan Fitur IndoBERT</p>
  </div>
  <div class="ap-pill">IndoBERT + LSTM</div>
</div>
"""

EMPTY_HTML = """
<div class="rs-empty">
  <div class="ic">🔍</div>
  <h4>Hasil analisis akan tampil di sini</h4>
  <p>Masukkan teks berita di sebelah kiri, lalu tekan tombol <b>Analisis Berita Hoax</b>.</p>
  <div class="rs-steps"><span>Preprocessing</span><i>›</i><span>IndoBERT</span><i>›</i><span>LSTM</span><i>›</i><span>Hasil</span></div>
</div>
"""


def _pct(x: float) -> str:
    return f"{x * 100:.2f}".replace(".", ",") + "%"


def result_html(probs, n_tokens) -> str:
    pred = int(probs[1] > probs[0])
    conf = probs[pred]
    if pred == 1:
        c, verdict = "#F43F5E", "Terindikasi HOAX"
        desc = "Pola teks ini lebih mirip dengan berita hoax (TurnBackHoax) pada data latih model."
    else:
        c, verdict = "#10B981", "Terindikasi VALID"
        desc = "Pola teks ini lebih mirip dengan berita dari portal berita resmi pada data latih model."

    info = []
    if conf < 0.60:
        info.append("Selisih probabilitas kedua kelas cukup kecil, sehingga hasil ini sebaiknya ditinjau lebih lanjut.")
    # if n_tokens >= MAX_LENGTH:
    #     info.append(f"Teks mencapai batas {MAX_LENGTH} token, sehingga bagian akhir teks tidak ikut dianalisis.")
    info_html = f'<div class="rs-info">{"".join(f"<div>{m}</div>" for m in info)}</div>' if info else ""

    return f"""
<div class="rs-card" style="--c:{c}">
  <div class="rs-top">
    <div class="rs-ring" style="background:conic-gradient({c} {conf * 360:.1f}deg, #1E293B 0)">
      <div><b>{_pct(conf)}</b><span>keyakinan</span></div>
    </div>
    <div>
      <div class="rs-eyebrow">Hasil Analisis</div>
      <div class="rs-verdict">{verdict}</div>
      <p>{desc}</p>
    </div>
  </div>
  <div class="rs-bars">
    <div class="rs-row">
      <div class="lbl"><span style="color:#34D399">VALID</span><b>{_pct(probs[0])}</b></div>
      <div class="bar"><div style="width:{probs[0] * 100:.2f}%;background:linear-gradient(90deg,#059669,#34D399)"></div></div>
    </div>
    <div class="rs-row">
      <div class="lbl"><span style="color:#FB7185">HOAX</span><b>{_pct(probs[1])}</b></div>
      <div class="bar"><div style="width:{probs[1] * 100:.2f}%;background:linear-gradient(90deg,#E11D48,#FB7185)"></div></div>
    </div>
  </div>
  {info_html}
  <div class="rs-foot">Hasil ini merupakan prediksi model machine learning, bukan verifikasi fakta.
  Tetap periksa kebenaran berita melalui sumber resmi.</div>
</div>"""


st.html(APP_CSS)
st.html(HEADER_HTML)

tab_prediksi, tab_arsitektur = st.tabs(["🔍 Prediksi Berita", "🧠 Arsitektur Model"])

# -----------------------------------------------------------------------------
# TAB 1 — Prediksi
# -----------------------------------------------------------------------------
with tab_prediksi:
    col_in, col_out = st.columns([1.3, 1], gap="large")

    with col_in:
        st.html('<div class="ap-sec"><small>Input</small><b>Masukkan Teks Berita</b></div>')
        teks = st.text_area(
            "Teks berita",
            height=300,
            placeholder="Tempel judul dan/atau isi berita di sini...",
            label_visibility="collapsed",
        )
        klik = st.button("Analisis Berita Hoax", type="primary", width="stretch")
        st.html(
            '<div class="ap-tips"><span>📝 Judul + isi berita</span>'
            '<span>🇮🇩 Bahasa Indonesia</span><span>✂️ Maks. 128 token dianalisis</span></div>'
        )

    with col_out:
        st.html('<div class="ap-sec"><small>Output</small><b>Hasil Analisis</b></div>')

        if klik:
            teks_bersih = clean_text(teks) if teks.strip() else ""
            if not teks.strip():
                st.session_state.pop("hasil", None)
                st.warning("Teks berita masih kosong. Silakan masukkan teks terlebih dahulu.")
            elif not teks_bersih:
                st.session_state.pop("hasil", None)
                st.warning("Teks tidak mengandung kata yang bisa dianalisis setelah preprocessing.")
            else:
                with st.spinner("Menganalisis berita..."):
                    probs, n_tokens = predict(teks_bersih)
                st.session_state["hasil"] = {"teks": teks, "probs": probs, "n_tokens": n_tokens}

        hasil = st.session_state.get("hasil")
        if hasil:
            if hasil["teks"] != teks:
                st.html('<div class="rs-stale">Teks sudah diubah. Tekan <b>Analisis Berita Hoax</b> lagi untuk memperbarui hasil.</div>')
            st.html(result_html(hasil["probs"], hasil["n_tokens"]))
        elif not klik:
            st.html(EMPTY_HTML)

# -----------------------------------------------------------------------------
# TAB 2 — Arsitektur
# -----------------------------------------------------------------------------
with tab_arsitektur:
    st.html(build_arsitektur_html())
