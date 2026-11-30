"""YouTube Data API v3 Publishing and State-Tracking Module (uploader.py).

Provides headless publishing for YouTube Shorts:
1. Headless OAuth2 Authentication using refresh tokens (YT_REFRESH_TOKEN, YT_CLIENT_ID, YT_CLIENT_SECRET).
2. Anti-Duplicate Publishing Ledger (processed_videos.json) with atomic state persistence.
3. Resumable Chunked Uploads with exponential backoff & jitter for HTTP 429/5xx transient errors.
4. Automatic High-Score Selection: Finds and uploads the highest-scoring Short from ./studio_clips/.
"""

import argparse
import datetime
import json
import logging
import os
import random
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
except ImportError:
    Credentials = None
    build = None
    HttpError = Exception
    MediaFileUpload = None

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("uploader")

RETRIABLE_STATUS_CODES = {429, 500, 502, 503, 504}
YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
DEFAULT_LEDGER_PATH = Path("processed_videos.json")
DEFAULT_STUDIO_DIR = Path("./studio_clips")
DEFAULT_WORK_DIR = Path("./work")


# ==============================================================================
# 1. State Tracker & Anti-Duplicate Ledger
# ==============================================================================

class StateTracker:
    """Manages processed_videos.json ledger with atomic saves to prevent duplicate uploads."""

    def __init__(self, ledger_path: Union[str, Path] = DEFAULT_LEDGER_PATH):
        self.ledger_path = Path(ledger_path).resolve()
        self.data: Dict[str, Any] = {"processed_source_ids": [], "uploaded_shorts": []}
        self.load()

    def load(self) -> None:
        """Load state ledger from disk or initialize empty ledger."""
        if self.ledger_path.is_file():
            try:
                content = self.ledger_path.read_text(encoding="utf-8")
                self.data = json.loads(content)
                if not isinstance(self.data.get("processed_source_ids"), list):
                    self.data["processed_source_ids"] = []
                if not isinstance(self.data.get("uploaded_shorts"), list):
                    self.data["uploaded_shorts"] = []
            except Exception as exc:
                logger.warning(f"Corrupted ledger at {self.ledger_path}, initializing empty: {exc}")
                self.data = {"processed_source_ids": [], "uploaded_shorts": []}
        else:
            self.save()

    def is_processed(self, source_id: str) -> bool:
        """Check if a source video or clip ID has already been published."""
        clean_id = str(source_id).strip()
        return clean_id in self.data["processed_source_ids"]

    def record_upload(
        self,
        source_id: str,
        short_id: str,
        title: str,
        privacy_status: str = "unlisted",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Atomically record a successful Short upload in the ledger."""
        clean_id = str(source_id).strip()
        if clean_id not in self.data["processed_source_ids"]:
            self.data["processed_source_ids"].append(clean_id)

        entry = {
            "source_id": clean_id,
            "youtube_short_id": short_id,
            "short_url": f"https://youtube.com/shorts/{short_id}",
            "title": title,
            "privacy_status": privacy_status,
            "uploaded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "metadata": metadata or {},
        }
        self.data["uploaded_shorts"].append(entry)
        self.save()
        logger.info(f"Recorded upload in ledger: '{clean_id}' -> Short ID: {short_id}")

    def save(self) -> None:
        """Atomically write ledger to disk to prevent half-written file corruption."""
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = self.ledger_path.parent
        with tempfile.NamedTemporaryFile("w", dir=temp_dir, delete=False, encoding="utf-8") as tf:
            json.dump(self.data, tf, indent=2)
            temp_name = tf.name

        shutil.move(temp_name, self.ledger_path)


# ==============================================================================
# 2. Metadata Formatting
# ==============================================================================

def format_shorts_metadata(
    title: str,
    description: Optional[str] = None,
    tags: Optional[List[str]] = None,
    hook_kicker: Optional[str] = None,
) -> Tuple[str, str, List[str]]:
    """Format and optimize title, description, and tags for US gaming YouTube Shorts.

    Guarantees:
      - Title is strictly capped at 100 characters.
      - Includes trending GTA 6 tags (#GTA6 #Gaming #Shorts).
    """
    clean_title = title.strip()
    # Strip any existing hashtags to rebuild cleanly
    base_title = re.sub(r"#\w+", "", clean_title).strip()

    # Append core hashtags
    formatted_title = f"{base_title} #GTA6 #Gaming #Shorts"
    if len(formatted_title) > 100:
        # Truncate base title safely
        max_base = 100 - len(" #GTA6 #Gaming #Shorts")
        base_title = base_title[:max_base].rstrip()
        formatted_title = f"{base_title} #GTA6 #Gaming #Shorts"

    # Description
    desc_lines = [formatted_title]
    if hook_kicker:
        desc_lines.append(f"\n{hook_kicker.strip()}")
    desc_lines.extend([
        "\nInsane GTA 6 moments & gameplay highlights! Drop a like and subscribe for daily GTA 6 Shorts.",
        "",
        "#GTA6 #Gaming #Shorts #GrandTheftAuto6 #GTAOnline #RockstarGames",
    ])
    if description:
        desc_lines.insert(1, f"\n{description.strip()}")

    formatted_desc = "\n".join(desc_lines)

    # Standardized gaming tags
    base_tags = [
        "GTA6", "GTA 6", "Gaming", "Shorts", "YouTube Shorts",
        "Grand Theft Auto 6", "GTA Online", "Rockstar Games", "GTA6 Gameplay",
    ]
    if tags:
        for t in tags:
            clean_tag = t.strip("# ").strip()
            if clean_tag and clean_tag not in base_tags:
                base_tags.append(clean_tag)

    return formatted_title, formatted_desc, base_tags[:15]


# ==============================================================================
# 3. YouTube Publisher with Resumable Uploads & Exponential Backoff
# ==============================================================================

class YouTubePublisher:
    """Handles OAuth2 authentication and upload streaming with retry backoff."""

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        refresh_token: Optional[str] = None,
        ledger_path: Union[str, Path] = DEFAULT_LEDGER_PATH,
    ):
        self.client_id = client_id or os.environ.get("YT_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("YT_CLIENT_SECRET")
        self.refresh_token = refresh_token or os.environ.get("YT_REFRESH_TOKEN")
        self.state_tracker = StateTracker(ledger_path=ledger_path)
        self._service = None

    def _get_service(self):
        """Build authorized YouTube Data API v3 client."""
        if self._service is None:
            if not (self.client_id and self.client_secret and self.refresh_token):
                missing = []
                if not self.client_id:
                    missing.append("YT_CLIENT_ID")
                if not self.client_secret:
                    missing.append("YT_CLIENT_SECRET")
                if not self.refresh_token:
                    missing.append("YT_REFRESH_TOKEN")
                raise ValueError(
                    f"Missing required YouTube OAuth2 credentials: {', '.join(missing)}. "
                    "Please configure secrets in GitHub Actions or your environment."
                )

            if Credentials is None or build is None:
                raise RuntimeError(
                    "Google API client libraries are not installed. "
                    "Install via: pip install google-api-python-client google-auth-oauthlib"
                )

            creds = Credentials(
                token=None,
                refresh_token=self.refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=self.client_id,
                client_secret=self.client_secret,
                scopes=[YOUTUBE_UPLOAD_SCOPE],
            )
            self._service = build("youtube", "v3", credentials=creds)

        return self._service

    def upload_short(
        self,
        video_path: Union[str, Path],
        source_id: str,
        title: str,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        hook_kicker: Optional[str] = None,
        privacy_status: str = "unlisted",
        max_retries: int = 5,
    ) -> str:
        """Upload vertical MP4 as YouTube Short with exponential backoff on HTTP 429/5xx.

        Args:
            video_path: Path to rendered MP4 video.
            source_id: Unique source identifier for anti-duplicate ledger.
            title: Title for the Short.
            description: Optional extra description text.
            tags: Optional tags list.
            hook_kicker: Optional top hook kicker.
            privacy_status: 'unlisted', 'public', or 'private'.
            max_retries: Maximum retries on transient errors.

        Returns:
            str: Uploaded YouTube video ID.
        """
        clean_source_id = str(source_id).strip()
        if self.state_tracker.is_processed(clean_source_id):
            raise FileExistsError(
                f"Anti-duplicate prevention: Source '{clean_source_id}' was already uploaded."
            )

        video_file = Path(video_path).resolve()
        if not video_file.is_file():
            raise FileNotFoundError(f"Video file not found: {video_file}")
        if video_file.stat().st_size == 0:
            raise ValueError(f"Video file is empty (0 bytes): {video_file}")

        final_title, final_desc, final_tags = format_shorts_metadata(
            title=title,
            description=description,
            tags=tags,
            hook_kicker=hook_kicker,
        )

        youtube = self._get_service()
        body = {
            "snippet": {
                "title": final_title,
                "description": final_desc,
                "tags": final_tags,
                "categoryId": "20",  # Gaming
                "defaultLanguage": "en",
                "defaultAudioLanguage": "en",
            },
            "status": {
                "privacyStatus": privacy_status,
                "selfDeclaredMadeForKids": False,
            },
        }

        # 5MB chunk size for resumable streaming
        media = MediaFileUpload(
            str(video_file),
            mimetype="video/mp4",
            chunksize=5 * 1024 * 1024,
            resumable=True,
        )

        request = youtube.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        logger.info(f"Initiating resumable upload for '{final_title}' (privacy={privacy_status})...")
        response = None
        attempt = 0

        # Exponential backoff loop with jitter
        while response is None:
            try:
                status, response = request.next_chunk()
                if status:
                    pct = int(status.progress() * 100)
                    logger.info(f"Upload progress: {pct}%")

            except HttpError as err:
                status_code = err.resp.status if hasattr(err, "resp") else None
                if status_code in RETRIABLE_STATUS_CODES and attempt < max_retries:
                    attempt += 1
                    sleep_time = min(60.0, (2 ** attempt) + random.uniform(0.5, 2.0))
                    logger.warning(
                        f"Transient YouTube API error (HTTP {status_code}). Retrying in {sleep_time:.2f}s "
                        f"(attempt {attempt}/{max_retries})..."
                    )
                    time.sleep(sleep_time)
                else:
                    logger.error(f"Non-retriable YouTube API error (HTTP {status_code}): {err}")
                    raise

            except (socket.error, OSError) as net_err:
                if attempt < max_retries:
                    attempt += 1
                    sleep_time = min(60.0, (2 ** attempt) + random.uniform(0.5, 2.0))
                    logger.warning(
                        f"Network socket error: {net_err}. Retrying in {sleep_time:.2f}s "
                        f"(attempt {attempt}/{max_retries})..."
                    )
                    time.sleep(sleep_time)
                else:
                    logger.error(f"Exceeded max retries after network error: {net_err}")
                    raise

        uploaded_id = response.get("id")
        if not uploaded_id:
            raise RuntimeError(f"Upload response missing video ID: {response}")

        logger.info(f"YouTube Short published successfully! Video ID: {uploaded_id}")
        logger.info(f"Watch Short at: https://youtube.com/shorts/{uploaded_id}")

        # Record in ledger
        self.state_tracker.record_upload(
            source_id=clean_source_id,
            short_id=uploaded_id,
            title=final_title,
            privacy_status=privacy_status,
            metadata={
                "video_size_mb": round(video_file.stat().st_size / (1024 * 1024), 2),
                "title": final_title,
            },
        )

        return uploaded_id


# ==============================================================================
# 4. Automatic Highest-Scoring Clip Discovery & Publishing
# ==============================================================================

def find_highest_scoring_unuploaded_clip(
    studio_dir: Path = DEFAULT_STUDIO_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> Optional[Dict[str, Any]]:
    """Discover the highest-scoring rendered studio clip that has not yet been uploaded."""
    state_tracker = StateTracker(ledger_path=ledger_path)

    # 1. Look for hotspot clips summary
    hotspot_path = work_dir / "hotspot_clips.json"
    candidates: List[Dict[str, Any]] = []

    if hotspot_path.is_file():
        try:
            candidates = json.loads(hotspot_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    # 2. Gather candidate information by inspecting edit plans
    scored_clips: List[Dict[str, Any]] = []

    # If no hotspot_clips.json, inspect individual edit_plan files
    if not candidates:
        for plan_file in work_dir.glob("*_edit_plan.json"):
            try:
                data = json.loads(plan_file.read_text(encoding="utf-8"))
                candidates.append(data)
            except Exception:
                pass

    for i, c in enumerate(candidates, 1):
        clip_id = c.get("clip_id") or f"clip_{i:02d}"
        target_mp4 = studio_dir / f"{clip_id}_final.mp4"

        if not target_mp4.is_file():
            # Check for generic matching files in studio_dir
            cand_files = list(studio_dir.glob(f"*{clip_id}*.mp4"))
            if cand_files:
                target_mp4 = cand_files[0]
            else:
                continue

        source_id = f"{c.get('source_video_id', 'source')}_{clip_id}"

        # Skip if already uploaded
        if state_tracker.is_processed(source_id) or state_tracker.is_processed(clip_id):
            logger.info(f"Skipping already-uploaded clip: {clip_id} ({source_id})")
            continue

        score = int(c.get("viral_score", 85))
        scored_clips.append({
            "clip_id": clip_id,
            "source_id": source_id,
            "video_path": str(target_mp4.resolve()),
            "viral_score": score,
            "main_title": c.get("main_title", "GTA 6 GAMEPLAY MOMENT"),
            "hook_kicker": c.get("hook_kicker", "HOW IS THIS POSSIBLE?! 🔥"),
            "overall_mood": c.get("overall_mood", "hype"),
        })

    if not scored_clips:
        # Fallback: check any .mp4 files in studio_dir
        for mp4 in studio_dir.glob("*.mp4"):
            clip_id = mp4.stem
            if not state_tracker.is_processed(clip_id):
                scored_clips.append({
                    "clip_id": clip_id,
                    "source_id": clip_id,
                    "video_path": str(mp4.resolve()),
                    "viral_score": 80,
                    "main_title": "GTA 6 GAMEPLAY MOMENT",
                    "hook_kicker": "HOW IS THIS POSSIBLE?! 🔥",
                    "overall_mood": "hype",
                })

    if not scored_clips:
        return None

    # Sort descending by viral score
    scored_clips.sort(key=lambda x: x["viral_score"], reverse=True)
    return scored_clips[0]


def upload_highest_scoring_studio_clip(
    studio_dir: Path = DEFAULT_STUDIO_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    privacy_status: str = "unlisted",
    dry_run: bool = False,
) -> Optional[Dict[str, Any]]:
    """Select highest-scoring unuploaded clip and publish it to YouTube Shorts."""
    candidate = find_highest_scoring_unuploaded_clip(
        studio_dir=studio_dir,
        work_dir=work_dir,
        ledger_path=ledger_path,
    )
    if not candidate:
        logger.info("No unuploaded candidate clips found in studio_clips/.")
        return None

    logger.info(
        f"Selected top viral clip for publishing: '{candidate['clip_id']}' "
        f"(Score: {candidate['viral_score']}/100) -> {candidate['main_title']}"
    )

    if dry_run:
        logger.info("[DRY RUN] Skipping actual YouTube API upload.")
        return {
            "short_id": "dry_run_id_12345",
            "url": "https://youtube.com/shorts/dry_run_id_12345",
            "title": candidate["main_title"],
            "viral_score": candidate["viral_score"],
            "privacy_status": privacy_status,
        }

    publisher = YouTubePublisher(ledger_path=ledger_path)
    short_id = publisher.upload_short(
        video_path=candidate["video_path"],
        source_id=candidate["source_id"],
        title=candidate["main_title"],
        hook_kicker=candidate["hook_kicker"],
        privacy_status=privacy_status,
    )

    return {
        "short_id": short_id,
        "url": f"https://youtube.com/shorts/{short_id}",
        "title": candidate["main_title"],
        "viral_score": candidate["viral_score"],
        "privacy_status": privacy_status,
    }


# ==============================================================================
# 5. CLI Entry Point
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="YouTube Shorts Headless Publishing CLI")
    parser.add_argument("--clip", type=str, help="Specific video path to upload")
    parser.add_argument("--title", type=str, default="GTA 6 INSANE MOMENT", help="Title for the Short")
    parser.add_argument("--source-id", type=str, help="Unique source video ID for ledger")
    parser.add_argument(
        "--privacy",
        type=str,
        default="unlisted",
        choices=["public", "unlisted", "private"],
        help="Privacy status (default: unlisted)",
    )
    parser.add_argument(
        "--auto-highest",
        action="store_true",
        help="Automatically select and publish highest-scoring Short from studio_clips/",
    )
    parser.add_argument(
        "--studio-dir",
        type=str,
        default=str(DEFAULT_STUDIO_DIR),
        help="Path to studio_clips directory",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_WORK_DIR),
        help="Path to work directory",
    )
    parser.add_argument(
        "--ledger",
        type=str,
        default=str(DEFAULT_LEDGER_PATH),
        help="Path to processed_videos.json ledger",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without calling YouTube API",
    )

    args = parser.parse_args()

    if args.auto_highest:
        result = upload_highest_scoring_studio_clip(
            studio_dir=Path(args.studio_dir),
            work_dir=Path(args.work_dir),
            ledger_path=Path(args.ledger),
            privacy_status=args.privacy,
            dry_run=args.dry_run,
        )
        if result:
            print(json.dumps(result, indent=2))
        else:
            print(json.dumps({"message": "No new clips to upload."}, indent=2))
        sys.exit(0)

    if not args.clip:
        parser.error("Must specify --clip <path> or --auto-highest.")

    clip_file = Path(args.clip)
    source_id = args.source_id or clip_file.stem

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "clip": str(clip_file),
            "title": args.title,
            "privacy": args.privacy,
        }, indent=2))
        sys.exit(0)

    publisher = YouTubePublisher(ledger_path=args.ledger)
    short_id = publisher.upload_short(
        video_path=clip_file,
        source_id=source_id,
        title=args.title,
        privacy_status=args.privacy,
    )
    print(json.dumps({"short_id": short_id, "url": f"https://youtube.com/shorts/{short_id}"}, indent=2))


if __name__ == "__main__":
    main()
