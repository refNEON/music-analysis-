import base64
import hashlib
import hmac
import os
import time
import re
import tempfile
import json
import ssl
import uuid
from pathlib import Path
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
import librosa
import librosa.display
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from urllib3 import PoolManager
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import atexit

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*", "supports_credentials": True}})

UPLOAD_ROOT = "audio_processing_root"
UPLOAD_FOLDER = os.path.join(UPLOAD_ROOT, "uploads")
SEGMENT_FOLDER = os.path.join(UPLOAD_ROOT, "audio_segments")
CONVERTED_FOLDER = os.path.join(UPLOAD_ROOT, "converted_wav")

for folder in [UPLOAD_ROOT, UPLOAD_FOLDER, SEGMENT_FOLDER, CONVERTED_FOLDER]:
    os.makedirs(folder, exist_ok=True)

uploaded_files = set()

#此处填写自己的arcloud信息
ACR_CONFIG = {
    "ACCESS_KEY": "",
    "ACCESS_SECRET": "",
    "HOST": "identify-cn-north-1.acrcloud.cn"
}

def get_safe_abs_path(relative_path, allowed_base_folders=None):
    if not relative_path or not os.path.exists(relative_path):
        print(f"路径无效或文件不存在：{relative_path}")
        return None

    abs_path = os.path.abspath(relative_path)
    default_allowed = [
        os.path.abspath(UPLOAD_FOLDER),
        os.path.abspath(SEGMENT_FOLDER),
        os.path.abspath(CONVERTED_FOLDER)
    ]
    allowed_folders = allowed_base_folders or default_allowed

    if not any(abs_path.startswith(allowed) for allowed in allowed_folders):
        print(f"路径安全检查失败：{abs_path} 不在允许目录内")
        return None

    return abs_path

def log_operation(operation, detail=""):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    print(f"[{timestamp}] [{operation}] {detail}")

class SSLAdapter(HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False):
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        context.set_ciphers("HIGH:!aNULL:!MD5:!RC4")
        self.poolmanager = PoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            ssl_context=context
        )

def create_session_with_retry(retries=3, backoff_factor=0.5, timeout=15):
    session = requests.Session()
    session.timeout = timeout

    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(500, 502, 504, 429)
    )

    adapter = SSLAdapter(max_retries=retry)
    session.mount('http://', adapter)
    session.mount('https://', adapter)

    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36',
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'zh-CN,zh;q=0.9'
    })

    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    return session

class SafeDataAccessor:
    @staticmethod
    def get_value(data, keys, default=None):
        if not isinstance(data, dict):
            log_operation("DataError", f"非字典类型: {type(data)}，数据片段: {str(data)[:100]}")
            return default

        current = data
        for key in keys:
            if not isinstance(current, dict):
                log_operation("DataError", f"无法访问键 {key}: 当前数据类型为 {type(current)}")
                return default
            if key not in current:
                log_operation("DataError", f"键 {key} 不存在，可用键: {list(current.keys())}")
                return default
            current = current[key]
        return current

    @staticmethod
    def get_list_item(data, keys, index, default=None):
        list_data = SafeDataAccessor.get_value(data, keys, [])
        if not isinstance(list_data, list):
            log_operation("DataError", f"预期列表类型，实际为 {type(list_data)}")
            return default
        if index < 0 or index >= len(list_data):
            log_operation("DataError", f"列表索引 {index} 越界，长度: {len(list_data)}")
            return default
        return list_data[index]

class EncodingUtils:
    @staticmethod
    def fix_text_encoding(text):
        if not text:
            return ""
        if not isinstance(text, str):
            text = str(text)

        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                return text.encode('latin-1').decode(encoding, errors='ignore').strip()
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue

        return text.strip()

class LyricsFetcher:
    @staticmethod
    def get_lyrics(song_title, artists=None):
        try:
            if not song_title or str(song_title).strip() == "":
                return "未提供有效的歌曲标题，无法获取歌词"

            song_title = EncodingUtils.fix_text_encoding(str(song_title).strip())
            artist_str = ""
            if isinstance(artists, list) and len(artists) > 0:
                artist = artists[0]
                if isinstance(artist, dict) and 'name' in artist:
                    artist_str = EncodingUtils.fix_text_encoding(str(artist['name']).strip())

            search_query = f"{song_title} {artist_str}".strip() or song_title
            log_operation("LyricsSearch", f"查询关键词: {search_query}")
            session = create_session_with_retry()

            try:
                from urllib.parse import quote
                encoded_query = quote(search_query, encoding='utf-8')
                search_url = f"https://music.163.com/api/search/get?type=1&s={encoded_query}&limit=1"
                resp = session.get(search_url)
                resp.encoding = 'utf-8'
                song_item = SafeDataAccessor.get_list_item(resp.json(), ["result", "songs"], 0)

                if song_item and song_item.get("id"):
                    lyric_url = f"https://music.163.com/api/song/lyric?id={song_item['id']}&lv=1"
                    lyric_resp = session.get(lyric_url)
                    lyric_resp.encoding = 'utf-8'
                    lyrics = SafeDataAccessor.get_value(lyric_resp.json(), ["lrc", "lyric"], "")
                    if lyrics:
                        return EncodingUtils.fix_text_encoding(lyrics).strip()
            except Exception as e:
                log_operation("LyricsError", f"网易云失败: {str(e)}")

            try:
                from urllib.parse import quote
                from bs4 import BeautifulSoup

                encoded_query = quote(search_query, encoding='utf-8')
                search_url = f"https://u.y.qq.com/cgi-bin/musicu.fcg?format=json&inCharset=utf8&outCharset=utf-8&notice=0&platform=yqq.json&needNewCode=0&data=%7B%22keyword%22%3A%22{encoded_query}%22%2C%22pageNo%22%3A1%2C%22pageSize%22%3A1%2C%22type%22%3A0%7D"
                resp = session.get(search_url)
                resp.encoding = 'utf-8'
                resp_text = resp.text.strip()

                jsonp_match = re.match(r'^callback\((.*)\)$', resp_text)
                qq_data = json.loads(jsonp_match.group(1)) if jsonp_match else resp.json()
                song_item = SafeDataAccessor.get_list_item(qq_data, ["data", "song", "list"], 0)

                if song_item and song_item.get("mid"):
                    lyric_page = session.get(f"https://y.qq.com/n/ryqq/songDetail/{song_item['mid']}")
                    lyric_page.encoding = 'utf-8'
                    soup = BeautifulSoup(lyric_page.text, 'html.parser')
                    lyric_script = soup.find('script', string=re.compile(r'lyricInfo'))

                    if lyric_script:
                        lyric_match = re.search(r'"lyric":"(.*?)"', lyric_script.text, re.DOTALL)
                        if lyric_match:
                            lyrics = lyric_match.group(1).replace('\\n', '\n').replace('\\\\', '\\')
                            return LyricsFetcher.format_lyrics(EncodingUtils.fix_text_encoding(lyrics))
            except Exception as e:
                log_operation("LyricsError", f"QQ音乐失败: {str(e)}")

            return LyricsFetcher._baidu_lyric_fetch(song_title, artist_str)

        except Exception as e:
            error_msg = f"获取歌词失败: {EncodingUtils.fix_text_encoding(str(e))}"
            log_operation("LyricsError", error_msg)
            return error_msg

    @staticmethod
    def _baidu_lyric_fetch(song_title, artist_str):
        try:
            session = create_session_with_retry()
            search_query = f"{song_title} {artist_str} 完整歌词"
            params = {"wd": search_query, "tn": "baidurt", "ie": "utf-8", "rn": 5}
            resp = session.get("https://www.baidu.com/s", params=params)
            resp.encoding = 'utf-8'

            if resp.status_code != 200:
                return f"未找到《{song_title}》的歌词"

            from bs4 import BeautifulSoup
            soup = BeautifulSoup(resp.text, 'html.parser')
            selectors = ["div.lyric-content", "pre.lyric", "div[class*='lyric']", "div.c-abstract"]
            target_lyrics = None

            for selector in selectors:
                for elem in soup.select(selector):
                    preview_text = EncodingUtils.fix_text_encoding(elem.get_text().strip())
                    title_keywords = [song_title, song_title.replace("（", "(").replace("）", ")")]
                    has_relevant = any(kw in preview_text for kw in title_keywords if kw)
                    has_multiple_songs = len(re.findall(r'《[^》]+》', preview_text)) >= 2

                    if has_relevant and not has_multiple_songs and "歌词" in preview_text:
                        target_lyrics = preview_text
                        break
                if target_lyrics:
                    break

            if target_lyrics:
                clean_lyrics = re.sub(
                    r'更多歌词.*|下载.*|查看完整歌词.*|广告.*',
                    '',
                    target_lyrics,
                    flags=re.DOTALL | re.IGNORECASE
                )
                clean_lyrics = re.sub(r'《[^》]+》(?!.*' + re.escape(song_title) + r')', '', clean_lyrics)
                clean_lyrics = clean_lyrics.strip()
                if clean_lyrics:
                    return f"歌词预览:\n{clean_lyrics}\n\n建议: 在百度中搜索 '{search_query}' 获取完整内容"

            return f"未找到《{song_title}》的歌词，可尝试手动搜索"
        except Exception as e:
            log_operation("LyricsError", f"百度失败: {str(e)}")
            return f"未找到《{song_title}》的歌词"

    @staticmethod
    def format_lyrics(raw_lyrics):
        raw_lyrics = EncodingUtils.fix_text_encoding(raw_lyrics)
        if re.search(r'\[\d+:\d+\.\d+]', raw_lyrics):
            return raw_lyrics

        lines = [line.strip() for line in raw_lyrics.split('\n') if line.strip()]
        formatted = []
        seconds = 0
        valid_line_count = 0

        for line in lines:
            if valid_line_count > 0 and valid_line_count % 4 == 0:
                seconds += 10
            timestamp = f"[{seconds//60:02d}:{seconds%60:02d}]"
            formatted.append(f"{timestamp} {line}")
            seconds += 2
            valid_line_count += 1

        return '\n'.join(formatted)

class ACRCloudRecognizer:
    def __init__(self):
        self.access_key = ACR_CONFIG["ACCESS_KEY"]
        self.access_secret = ACR_CONFIG["ACCESS_SECRET"]
        self.requrl = f"http://{ACR_CONFIG['HOST']}/v1/identify"
        self.http_method = "POST"
        self.http_uri = "/v1/identify"
        self.data_type = "audio"
        self.signature_version = "1"

    def _generate_signature(self, timestamp):
        string_to_sign = f"{self.http_method}\n{self.http_uri}\n{self.access_key}\n{self.data_type}\n{self.signature_version}\n{str(timestamp)}"
        return base64.b64encode(
            hmac.new(
                self.access_secret.encode('ascii'),
                string_to_sign.encode('ascii'),
                digestmod=hashlib.sha1
            ).digest()
        ).decode('ascii')

    def recognize_segment(self, file_path):
        safe_path = get_safe_abs_path(file_path)
        if not safe_path:
            return {"status": "error", "message": "无效的音频片段路径"}

        try:
            with open(safe_path, 'rb') as f:
                audio_bytes = f.read()
            if len(audio_bytes) == 0:
                return {"status": "error", "message": "音频片段为空"}

            timestamp = time.time()
            signature = self._generate_signature(timestamp)
            files = [('sample', (os.path.basename(safe_path), audio_bytes, 'audio/wav'))]
            data = {
                'access_key': self.access_key,
                'sample_bytes': len(audio_bytes),
                'timestamp': str(timestamp),
                'signature': signature,
                'data_type': self.data_type,
                'signature_version': self.signature_version
            }

            session = create_session_with_retry(timeout=30)
            resp = session.post(self.requrl, files=files, data=data)
            resp.raise_for_status()
            result = resp.json()

            if isinstance(result, dict) and "metadata" in result and "music" in result["metadata"]:
                music_list = result["metadata"]["music"]
                for music in music_list:
                    if "title" in music and isinstance(music["title"], str):
                        music["title"] = EncodingUtils.fix_text_encoding(music["title"])
                    if "artists" in music and isinstance(music["artists"], list):
                        for artist in music["artists"]:
                            if "name" in artist and isinstance(artist["name"], str):
                                artist["name"] = EncodingUtils.fix_text_encoding(artist["name"])

            if not isinstance(result, dict):
                return {"status": "error", "message": "ACRCloud返回非字典数据"}
            return result

        except Exception as e:
            error_msg = f"识别失败: {str(e)}"
            log_operation("RecognitionError", error_msg)
            return {"status": "error", "message": error_msg}

class AudioSplitter:
    def __init__(self, segment_duration=10):
        self.segment_duration = segment_duration * 1000
        self.segment_folder = SEGMENT_FOLDER
        os.makedirs(self.segment_folder, exist_ok=True)

    def split_audio(self, input_path):
        safe_path = get_safe_abs_path(input_path)
        if not safe_path:
            log_operation("SplitError", "无效的输入音频路径")
            return []

        try:
            audio = AudioSegment.from_file(safe_path)
            total_duration = len(audio)
            temp_files = []

            for i in range(0, total_duration, self.segment_duration):
                end = i + self.segment_duration if (i + self.segment_duration) < total_duration else total_duration
                segment = audio[i:end]
                segment_filename = f"segment_{os.path.basename(safe_path)}_{i//1000}s_{end//1000}s.wav"
                segment_path = os.path.join(self.segment_folder, segment_filename)
                segment.export(segment_path, format='wav')

                if os.path.getsize(segment_path) == 0:
                    log_operation("SplitWarning", f"空片段跳过: {segment_path}")
                    continue
                temp_files.append(segment_path)
                log_operation("SplitSuccess", f"生成片段: {segment_path}（{os.path.getsize(segment_path)/1024:.2f}KB）")

            log_operation("SplitComplete", f"共生成 {len(temp_files)} 个有效片段")
            return temp_files
        except Exception as e:
            log_operation("SplitError", f"分割失败: {str(e)}")
            return []

    def clean_temp_files(self):
        try:
            for file in os.listdir(self.segment_folder):
                file_path = os.path.join(self.segment_folder, file)
                if os.path.isfile(file_path) and file.startswith("segment_"):
                    os.remove(file_path)
                    log_operation("Cleanup", f"删除片段: {file_path}")
            log_operation("CleanupComplete", "所有分割片段已清理")
        except Exception as e:
            log_operation("CleanupError", f"片段清理失败: {str(e)}")

class AudioFormatConverter:
    def __init__(self):
        self.supported_formats = ['mp3', 'flac', 'aac', 'ogg', 'wma', 'm4a', 'mp4']
        self.output_format = 'wav'
        self.output_codec = 'pcm_s16le'
        self.output_folder = CONVERTED_FOLDER
        os.makedirs(self.output_folder, exist_ok=True)

    def _get_file_ext(self, file_path):
        if not file_path or '.' not in file_path:
            return ''
        return file_path.split('.')[-1].lower()

    def convert_to_wav(self, input_path, overwrite=False):
        safe_path = get_safe_abs_path(input_path)
        if not safe_path:
            log_operation("ConvertError", "无效的输入音频路径")
            return None

        try:
            if os.path.getsize(safe_path) == 0:
                log_operation("ConvertError", "输入文件为空")
                return None

            input_ext = self._get_file_ext(safe_path)
            if input_ext == self.output_format:
                log_operation("ConvertSkip", f"{os.path.basename(safe_path)} 已是WAV格式")
                return safe_path

            if input_ext not in self.supported_formats:
                log_operation("ConvertError", f"不支持的格式 '{input_ext}'，支持: {self.supported_formats}")
                return None

            base_name = os.path.splitext(os.path.basename(safe_path))[0]
            output_path = os.path.join(self.output_folder, f"{base_name}.{self.output_format}")

            if os.path.exists(output_path) and not overwrite:
                log_operation("ConvertSkip", f"输出文件已存在（未开启覆盖）: {output_path}")
                return output_path

            try:
                audio = AudioSegment.from_file(safe_path, format=input_ext)
            except CouldntDecodeError:
                log_operation("ConvertError", "无法解码音频文件（可能损坏）")
                return None

            audio.export(output_path, format=self.output_format, codec=self.output_codec)

            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                log_operation("ConvertSuccess", f"转换完成: {safe_path} -> {output_path}")
                return output_path
            else:
                log_operation("ConvertError", "未生成有效WAV文件")
                return None

        except Exception as e:
            log_operation("ConvertError", f"转换异常: {str(e)}")
            return None

def analyze_audio(file_path):
    safe_path = get_safe_abs_path(file_path)
    if not safe_path:
        return {"status": "error", "message": "无效的音频文件路径"}

    try:
        y, sr = librosa.load(safe_path, sr=None, mono=False)
        duration = librosa.get_duration(y=y, sr=sr)
        channels = y.shape[0] if y.ndim > 1 else 1
        sample_count = y.size if y.ndim == 1 else y.shape[1]
        sample_width = librosa.get_samplerate(safe_path)
        bit_depth = sample_width * 8 if sample_width else 16

        y_mono = librosa.to_mono(y) if channels > 1 else y

        mel_spectrogram_db = librosa.power_to_db(librosa.feature.melspectrogram(y=y_mono, sr=sr), ref=np.max)
        mfcc = librosa.feature.mfcc(y=y_mono, sr=sr, n_mfcc=13)

        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        fig.suptitle(f"Audio Analysis - {os.path.basename(safe_path)}", fontsize=14)

        librosa.display.waveshow(y_mono, sr=sr, ax=axes[0])
        axes[0].set_title("Waveform (波形图)")
        axes[0].set_ylabel("Amplitude (振幅)")

        img1 = librosa.display.specshow(mel_spectrogram_db, sr=sr, x_axis='time', y_axis='mel', ax=axes[1])
        fig.colorbar(img1, ax=axes[1], format='%+2.0f dB')
        axes[1].set_title("Mel Spectrogram (梅尔频谱图)")
        axes[1].set_ylabel("Mel Frequency (梅尔频率)")

        img2 = librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=axes[2])
        fig.colorbar(img2, ax=axes[2])
        axes[2].set_title("MFCC Features (MFCC特征)")
        axes[2].set_xlabel("Time (时间)")

        plt.tight_layout()

        img_buffer = BytesIO()
        plt.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
        plt.close()

        return {
            "status": "success",
            "data": {
                "basic_params": {
                    "sample_rate": sr,
                    "duration": round(duration, 2),
                    "channels": channels,
                    "bit_depth": bit_depth,
                    "file_size": os.path.getsize(safe_path)
                },
                "analysis_params": {
                    "sample_count": sample_count,
                    "mfcc_dimension": mfcc.shape[0],
                    "mel_bins": mel_spectrogram_db.shape[0]
                },
                "visualization": img_base64
            }
        }

    except FileNotFoundError:
        return {"status": "error", "message": f"文件不存在: {file_path}"}
    except Exception as e:
        error_msg = f"分析失败: {str(e)}"
        if "ffmpeg" in str(e).lower():
            error_msg += "（请安装FFmpeg：conda install -c conda-forge ffmpeg 或 手动下载添加环境变量）"
        log_operation("AnalysisError", error_msg)
        return {"status": "error", "message": error_msg}

@app.route('/upload-audio', methods=['POST'])
def upload_audio():
    if 'audioFile' not in request.files:
        return jsonify({"status": "error", "message": "未提供音频文件"}), 400

    audio_file = request.files['audioFile']
    if audio_file.filename == '':
        return jsonify({"status": "error", "message": "未选择文件"}), 400

    try:
        file_ext = Path(audio_file.filename).suffix
        unique_filename = f"{uuid.uuid4()}{file_ext}"
        file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        audio_file.save(file_path)
        safe_file_path = get_safe_abs_path(file_path)
        uploaded_files.add(safe_file_path)
        log_operation("UploadSuccess", f"文件保存至: {safe_file_path}")

        splitter = AudioSplitter(segment_duration=10)
        temp_segments = splitter.split_audio(safe_file_path)
        if not temp_segments:
            os.remove(safe_file_path)
            uploaded_files.discard(safe_file_path)
            return jsonify({"status": "error", "message": "无法分割音频为有效片段"}), 400

        recognizer = ACRCloudRecognizer()
        all_results = []
        song_info_list = []

        for i, segment_path in enumerate(temp_segments):
            log_operation("RecognitionStart", f"识别第{i+1}/{len(temp_segments)}个片段")
            result = recognizer.recognize_segment(segment_path)
            all_results.append({
                "segment": f"第{i+1}段（{i*10}-{(i+1)*10}s）",
                "file_path": segment_path,
                "result": result
            })

            if isinstance(result, dict):
                metadata = result.get("metadata")
                if isinstance(metadata, dict):
                    music_list = metadata.get("music")
                    if isinstance(music_list, list):
                        for music in music_list:
                            if isinstance(music, dict):
                                song_info_list.append({
                                    "title": music.get("title", ""),
                                    "artists": music.get("artists", [])
                                })

        splitter.clean_temp_files()

        valid_titles = [info["title"] for info in song_info_list if info.get("title") and isinstance(info["title"], str)]
        most_common_title = "未识别到歌曲"
        most_common_song = None

        if valid_titles:
            from collections import Counter
            most_common_title = Counter(valid_titles).most_common(1)[0][0]
            most_common_song = next((info for info in song_info_list if info.get("title") == most_common_title), None)

        lyrics = ""
        if most_common_song and isinstance(most_common_song, dict):
            song_title = most_common_song.get("title", "")
            artists = most_common_song.get("artists", [])
            if song_title:
                lyrics = LyricsFetcher.get_lyrics(song_title, artists)
            else:
                lyrics = "未识别到有效歌曲标题"
        else:
            lyrics = "未识别到歌曲，无法获取歌词"

        return jsonify({
            "status": "success",
            "message": "上传、分割、识别完成",
            "data": {
                "original_file": {
                    "file_path": safe_file_path,
                    "file_name": unique_filename,
                    "file_size": os.path.getsize(safe_file_path)
                },
                "recognition": {
                    "total_segments": len(temp_segments),
                    "all_results": all_results,
                    "most_common_song": most_common_title,
                    "song_artists": most_common_song.get("artists", []) if most_common_song else []
                },
                "lyrics": lyrics
            }
        })

    except Exception as e:
        error_msg = f"上传处理失败: {str(e)}"
        log_operation("UploadError", error_msg)
        return jsonify({"status": "error", "message": error_msg}), 500

@app.route('/convert-to-wav', methods=['POST'])
def convert_to_wav():
    if 'audioFile' in request.files:
        audio_file = request.files['audioFile']
        if audio_file.filename == '':
            return jsonify({"status": "error", "message": "未选择文件"}), 400

        temp_ext = Path(audio_file.filename).suffix
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=temp_ext)
        audio_file.save(temp_file.name)
        temp_file.close()
        input_path = temp_file.name
    else:
        data = request.json
        input_path = data.get('file_path')
        if not input_path:
            return jsonify({"status": "error", "message": "未提供文件路径"}), 400

    overwrite = request.form.get('overwrite', 'false').lower() == 'true' if 'audioFile' in request.files else request.json.get('overwrite', False)
    converter = AudioFormatConverter()
    converted_path = converter.convert_to_wav(input_path, overwrite=overwrite)

    if 'audioFile' in request.files and os.path.exists(input_path):
        os.remove(input_path)

    if converted_path and os.path.exists(converted_path):
        return jsonify({
            "status": "success",
            "message": "格式转换成功",
            "data": {
                "converted_path": converted_path,
                "format": "wav",
                "codec": "pcm_s16le",
                "file_size": os.path.getsize(converted_path)
            }
        })
    else:
        return jsonify({"status": "error", "message": "格式转换失败"}), 400

@app.route('/generate-params', methods=['POST'])
def generate_params():
    data = request.json
    file_path = data.get('file_path')
    if not file_path:
        return jsonify({"status": "error", "message": "未提供文件路径"}), 400

    analysis_result = analyze_audio(file_path)
    return jsonify(analysis_result)

@app.route('/extract-lyrics', methods=['POST'])
def extract_lyrics():
    try:
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify({"status": "error", "message": "请求数据必须是JSON对象"}), 400

        song_title = data.get('song_title')
        artists = data.get('artists', [])
        if song_title and isinstance(song_title, str):
            lyrics = LyricsFetcher.get_lyrics(song_title, artists)
            return jsonify({
                "status": "success",
                "data": {"lyrics": lyrics, "song_title": song_title, "artists": artists}
            })

        file_path = data.get('file_path')
        if file_path and os.path.exists(file_path):
            safe_path = get_safe_abs_path(file_path)
            if not safe_path:
                return jsonify({"status": "error", "message": "无效的文件路径"}), 400

            splitter = AudioSplitter(segment_duration=10)
            segments = splitter.split_audio(safe_path)
            if not segments:
                return jsonify({"status": "error", "message": "无法分割音频文件"}), 400

            recognizer = ACRCloudRecognizer()
            result = recognizer.recognize_segment(segments[0])
            splitter.clean_temp_files()

            music_info = SafeDataAccessor.get_value(result, ["metadata", "music", 0])
            if isinstance(music_info, dict):
                title = music_info.get("title", "")
                artists = music_info.get("artists", [])
                if title:
                    lyrics = LyricsFetcher.get_lyrics(title, artists)
                    return jsonify({
                        "status": "success",
                        "data": {"lyrics": lyrics, "song_title": title, "artists": artists}
                    })

            return jsonify({"status": "error", "message": "无法从音频中识别出有效歌曲信息"}), 400

        return jsonify({"status": "error", "message": "缺少有效的歌曲标题或文件路径"}), 400

    except Exception as e:
        error_msg = f"歌词提取异常: {str(e)}"
        log_operation("LyricsInterfaceError", error_msg)
        return jsonify({"status": "error", "message": error_msg}), 500

@app.route('/download', methods=['GET'])
def download_file():
    file_path = request.args.get('file_path')
    safe_path = get_safe_abs_path(file_path)
    if not safe_path:
        return jsonify({"status": "error", "message": "文件不存在或无权访问"}), 404

    try:
        return send_file(
            safe_path,
            as_attachment=True,
            download_name=os.path.basename(safe_path),
            mimetype='audio/wav' if safe_path.endswith('.wav') else 'audio/*'
        )
    except Exception as e:
        error_msg = f"下载失败: {str(e)}"
        log_operation("DownloadError", error_msg)
        return jsonify({"status": "error", "message": error_msg}), 500

@app.route('/cleanup', methods=['POST'])
def cleanup():
    try:
        for file_path in uploaded_files:
            if os.path.exists(file_path):
                os.remove(file_path)
                log_operation("Cleanup", f"删除原始文件: {file_path}")
        uploaded_files.clear()

        for file in os.listdir(CONVERTED_FOLDER):
            file_path = os.path.join(CONVERTED_FOLDER, file)
            if os.path.isfile(file_path) and file.endswith('.wav'):
                os.remove(file_path)
                log_operation("Cleanup", f"删除转换文件: {file_path}")

        splitter = AudioSplitter()
        splitter.clean_temp_files()

        return jsonify({"status": "success", "message": "所有临时文件已清理完成"})
    except Exception as e:
        error_msg = f"清理失败: {str(e)}"
        log_operation("CleanupError", error_msg)
        return jsonify({"status": "error", "message": error_msg}), 500

@atexit.register
def auto_cleanup_on_exit():
    log_operation("AutoCleanup", "程序退出，开始自动清理临时文件...")
    try:
        for file_path in uploaded_files:
            if os.path.exists(file_path):
                os.remove(file_path)
        for folder in [CONVERTED_FOLDER, SEGMENT_FOLDER]:
            for file in os.listdir(folder):
                file_path = os.path.join(folder, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
        log_operation("AutoCleanupComplete", "所有临时文件已自动清理")
    except Exception as e:
        log_operation("AutoCleanupError", f"自动清理失败: {str(e)}")

if __name__ == "__main__":
    log_operation("ServerStart", f"音频处理服务启动，端口: 5000")
    log_operation("ServerConfig", f"上传目录: {os.path.abspath(UPLOAD_FOLDER)}")
    log_operation("ServerConfig", f"转换目录: {os.path.abspath(CONVERTED_FOLDER)}")
    log_operation("ServerConfig", f"片段目录: {os.path.abspath(SEGMENT_FOLDER)}")
    app.run(host='0.0.0.0', port=5000, debug=True)