const API_BASE = "http://localhost:8000";

const backendStatus = document.getElementById("backend-status");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const filePill = document.getElementById("file-pill");
const fileNameSpan = document.getElementById("file-name");
const clearFileBtn = document.getElementById("clear-file");
const scanBtn = document.getElementById("scan-btn");
const fakeScoreEl = document.getElementById("fake-score");
const realScoreEl = document.getElementById("real-score");
const verdictText = document.getElementById("verdict-text");
const verdictCaption = document.getElementById("verdict-caption");
const toggleButtons = document.querySelectorAll(".toggle-btn");
const timeline = document.getElementById("timeline");
const timelineBar = document.getElementById("timeline-bar");

let selectedFile = null;
let selectedMediaType = "image";

// ---- Backend health check ----
async function pingBackend() {
  try {
    const res = await fetch(API_BASE + "/api/health");
    if (!res.ok) throw new Error();
    const data = await res.json();
    backendStatus.textContent = "Backend online: " + (data.model || "OK");
    backendStatus.className = "status-pill status-pill--ok";
  } catch (e) {
    backendStatus.textContent = "Backend offline";
    backendStatus.className = "status-pill status-pill--error";
  }
}

pingBackend();

// ---- Type toggle ----
toggleButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    toggleButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedMediaType = btn.dataset.type;
  });
});

// ---- Dropzone handlers ----
dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-over");
});

dropzone.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (!file) return;
  handleFile(file);
});

fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  handleFile(file);
});

function handleFile(file) {
  selectedFile = file;
  fileNameSpan.textContent = file.name;
  filePill.hidden = false;
  scanBtn.disabled = false;

  const ext = file.name.toLowerCase();
  if (ext.match(/\.(mp4|mov|mkv|webm)$/)) {
    selectedMediaType = "video";
  } else {
    selectedMediaType = "image";
  }
  toggleButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.type === selectedMediaType);
  });
}

clearFileBtn.addEventListener("click", () => {
  selectedFile = null;
  filePill.hidden = true;
  scanBtn.disabled = true;
  fileInput.value = "";
});

// ---- Scan ----
scanBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  scanBtn.disabled = true;
  scanBtn.textContent = "Scanning…";
  verdictText.textContent = "Scanning…";
  verdictCaption.textContent = "Running the model on your content.";

  try {
    const formData = new FormData();
    formData.append("media_type", selectedMediaType);
    formData.append("file", selectedFile);

    const res = await fetch(API_BASE + "/api/detect", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      throw new Error("Scan failed");
    }

    const data = await res.json();
    updateResults(data);
  } catch (err) {
    console.error(err);
    verdictText.textContent = "Scan failed";
    verdictCaption.textContent =
      "The backend did not respond as expected. Is it running on port 8000?";
  } finally {
    scanBtn.disabled = !selectedFile;
    scanBtn.textContent = "Run authenticity scan";
  }
});

function percent(x) {
  if (typeof x !== "number") return "–";
  return (x * 100).toFixed(1) + "%";
}

function updateResults(data) {
  const fake = data.fake_score ?? 0;
  const real = data.real_score ?? 0;

  fakeScoreEl.textContent = percent(fake);
  realScoreEl.textContent = percent(real);

  verdictText.textContent = data.verdict || "Scan complete";
  verdictCaption.textContent =
    data.media_type === "video"
      ? "Averaged over multiple frames from your video."
      : "Prediction based on a deepfake-tuned face detector model.";

  if (data.media_type === "video" && Array.isArray(data.frame_results)) {
    timeline.hidden = false;
    timelineBar.innerHTML = "";
    data.frame_results.forEach((fr) => {
      const pill = document.createElement("div");
      const isFake = (fr.fake_score ?? 0) > (fr.real_score ?? 0);
      pill.className = "timeline-pill " + (isFake ? "fake" : "real");
      pill.textContent = (isFake ? "AI" : "Real") + " · f" + fr.index;
      timelineBar.appendChild(pill);
    });
  } else {
    timeline.hidden = true;
  }
}
