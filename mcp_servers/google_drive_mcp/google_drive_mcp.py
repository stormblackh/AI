#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Google Drive MCP Server - Access Google Drive files via MCP.

Tools:
- gdrive_list: List files in a folder
- gdrive_read: Read file content (with export for Google Docs/Sheets/Slides)
- gdrive_write: Write content to a file
- gdrive_search: Search files by query
- gdrive_download: Download file to local path
- gdrive_upload: Upload local file to Drive
- gdrive_mkdir: Create folder
- gdrive_delete: Delete file/folder
- gdrive_share: Share file with permissions
- gdrive_changes: Get changes since page token

Supports OAuth2 (user credentials) and Service Account authentication.
Auto-refreshes tokens and caches file lists (TTL 5 min).
"""
import sys
import os
import asyncio
import json
import logging
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, create_server, run_server

# Google Drive API imports (lazy-loaded)
_google_imports_available = False
try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google.oauth2.service_account import Credentials as ServiceAccountCredentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload, MediaIoBaseUpload
    from googleapiclient.errors import HttpError
    import io
    _google_imports_available = True
except ImportError:
    pass


# ==================== Configuration ====================

SCOPES = [
    'https://www.googleapis.com/auth/drive',
    'https://www.googleapis.com/auth/drive.file',
    'https://www.googleapis.com/auth/drive.readonly',
]

# MIME types for Google Workspace export
EXPORT_MIME_TYPES = {
    'application/vnd.google-apps.document': 'text/plain',      # Google Docs -> text
    'application/vnd.google-apps.spreadsheet': 'text/csv',     # Google Sheets -> CSV
    'application/vnd.google-apps.presentation': 'application/pdf',  # Google Slides -> PDF
    'application/vnd.google-apps.drawing': 'image/png',        # Google Drawings -> PNG
}

# Default export formats for different file types
DEFAULT_EXPORT_FORMATS = {
    'document': 'text/plain',
    'spreadsheet': 'text/csv',
    'presentation': 'application/pdf',
    'drawing': 'image/png',
}


# ==================== Data Classes ====================

@dataclass
class DriveFile:
    """Google Drive file metadata."""
    id: str
    name: str
    mime_type: str
    size: Optional[int] = None
    parents: List[str] = field(default_factory=list)
    modified_time: Optional[str] = None
    web_view_link: Optional[str] = None
    is_folder: bool = False
    is_google_workspace: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'name': self.name,
            'mimeType': self.mime_type,
            'size': self.size,
            'parents': self.parents,
            'modifiedTime': self.modified_time,
            'webViewLink': self.web_view_link,
            'isFolder': self.is_folder,
            'isGoogleWorkspace': self.is_google_workspace,
        }


@dataclass
class CachedFileList:
    """Cached file list with TTL."""
    files: List[DriveFile]
    folder_id: str
    timestamp: float
    ttl: int = 300  # 5 minutes default
    
    def is_valid(self) -> bool:
        return (time.time() - self.timestamp) < self.ttl


# ==================== Google Drive Provider ====================

class GoogleDriveProvider:
    """Google Drive API wrapper with caching and token management."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.service = None
        self.credentials = None
        self._cache: Dict[str, CachedFileList] = {}
        self._page_token: Optional[str] = None
        
    async def initialize(self, credentials_json: Optional[str] = None, token_json: Optional[str] = None):
        """Initialize Google Drive service with credentials."""
        if not _google_imports_available:
            raise RuntimeError(
                "Google Drive dependencies not installed. "
                "Run: pip install google-auth google-auth-oauthlib google-auth-httplib2 google-api-python-client"
            )
        
        # Load credentials from environment or parameters
        creds_json = credentials_json or os.environ.get('GOOGLE_DRIVE_CREDENTIALS_JSON')
        token_json = token_json or os.environ.get('GOOGLE_DRIVE_TOKEN_JSON')
        
        if creds_json:
            await self._load_credentials(creds_json, token_json)
        else:
            # Try default locations
            default_creds = Path.home() / '.config' / 'gdrive' / 'credentials.json'
            default_token = Path.home() / '.config' / 'gdrive' / 'token.json'
            if default_creds.exists():
                await self._load_credentials(default_creds.read_text(), 
                    default_token.read_text() if default_token.exists() else None)
            else:
                raise RuntimeError(
                    "No Google Drive credentials found. Set GOOGLE_DRIVE_CREDENTIALS_JSON "
                    "or place credentials.json in ~/.config/gdrive/"
                )
        
        # Build service
        self.service = build('drive', 'v3', credentials=self.credentials, cache_discovery=False)
        self.logger.info("Google Drive service initialized")
    
    async def _load_credentials(self, creds_json: str, token_json: Optional[str] = None):
        """Load OAuth2 credentials from JSON strings."""
        creds_data = json.loads(creds_json)
        
        # Check if it's a service account
        if creds_data.get('type') == 'service_account':
            self.credentials = ServiceAccountCredentials.from_service_account_info(
                creds_data, scopes=SCOPES
            )
            self.logger.info("Loaded service account credentials")
            return
        
        # User OAuth2 flow
        if token_json:
            token_data = json.loads(token_json)
            self.credentials = Credentials.from_authorized_user_info(token_data, SCOPES)
        else:
            # Try to load from file
            token_path = Path.home() / '.config' / 'gdrive' / 'token.json'
            if token_path.exists():
                self.credentials = Credentials.from_authorized_user_file(str(token_path), SCOPES)
        
        # Refresh if needed
        if self.credentials and self.credentials.expired and self.credentials.refresh_token:
            self.credentials.refresh(Request())
            self.logger.info("Refreshed expired credentials")
        
        # Save token back if we have a refresh token
        if self.credentials and self.credentials.refresh_token:
            token_path = Path.home() / '.config' / 'gdrive' / 'token.json'
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(self.credentials.to_json())
            self.logger.info("Saved refreshed token")
    
    def _get_cache_key(self, folder_id: str, query: str = "") -> str:
        """Generate cache key for folder listing."""
        return hashlib.md5(f"{folder_id}:{query}".encode()).hexdigest()
    
    def _get_cached_list(self, folder_id: str, query: str = "") -> Optional[List[DriveFile]]:
        """Get cached file list if valid."""
        key = self._get_cache_key(folder_id, query)
        cached = self._cache.get(key)
        if cached and cached.is_valid():
            self.logger.debug(f"Cache hit for folder {folder_id}")
            return cached.files
        return None
    
    def _set_cached_list(self, folder_id: str, files: List[DriveFile], query: str = ""):
        """Cache file list."""
        key = self._get_cache_key(folder_id, query)
        self._cache[key] = CachedFileList(files=files, folder_id=folder_id, timestamp=time.time())
        self.logger.debug(f"Cached {len(files)} files for folder {folder_id}")
    
    def _clear_cache(self, folder_id: Optional[str] = None):
        """Clear cache for folder or all."""
        if folder_id:
            keys_to_remove = [k for k, v in self._cache.items() if v.folder_id == folder_id]
            for k in keys_to_remove:
                del self._cache[k]
        else:
            self._cache.clear()
    
    async def list_files(
        self, 
        folder_id: str = 'root', 
        page_size: int = 100, 
        query: str = ""
    ) -> List[DriveFile]:
        """List files in a folder with optional query."""
        # Check cache first
        cached = self._get_cached_list(folder_id, query)
        if cached is not None:
            return cached
        
        # Build query
        q_parts = [f"'{folder_id}' in parents", "trashed=false"]
        if query:
            q_parts.append(query)
        full_query = " and ".join(q_parts)
        
        try:
            results = self.service.files().list(
                q=full_query,
                pageSize=page_size,
                fields="files(id,name,mimeType,size,parents,modifiedTime,webViewLink)",
                orderBy="folder,name"
            ).execute()
            
            files = []
            for f in results.get('files', []):
                is_folder = f.get('mimeType') == 'application/vnd.google-apps.folder'
                is_gw = f.get('mimeType', '').startswith('application/vnd.google-apps.')
                files.append(DriveFile(
                    id=f['id'],
                    name=f['name'],
                    mime_type=f['mimeType'],
                    size=int(f.get('size', 0)) if f.get('size') else None,
                    parents=f.get('parents', []),
                    modified_time=f.get('modifiedTime'),
                    web_view_link=f.get('webViewLink'),
                    is_folder=is_folder,
                    is_google_workspace=is_gw and not is_folder
                ))
            
            self._set_cached_list(folder_id, files, query)
            return files
            
        except HttpError as e:
            self.logger.error(f"Drive API error listing files: {e}")
            raise
    
    async def read_file(self, file_id: str, export_format: Optional[str] = None) -> Union[str, bytes]:
        """Read file content. Exports Google Workspace files."""
        try:
            # Get file metadata first
            file_meta = self.service.files().get(fileId=file_id, fields="mimeType,name").execute()
            mime_type = file_meta.get('mimeType', '')
            name = file_meta.get('name', '')
            
            # Handle Google Workspace files (need export)
            if mime_type in EXPORT_MIME_TYPES:
                export_mime = export_format or EXPORT_MIME_TYPES[mime_type]
                self.logger.info(f"Exporting {name} ({mime_type}) as {export_mime}")
                request = self.service.files().export_media(fileId=file_id, mimeType=export_mime)
                content = request.execute()
                if isinstance(content, bytes):
                    return content.decode('utf-8', errors='replace')
                return content
            
            # Regular file download
            request = self.service.files().get_media(fileId=file_id)
            content = request.execute()
            if isinstance(content, bytes):
                # Try to decode as text
                try:
                    return content.decode('utf-8')
                except UnicodeDecodeError:
                    return content  # Return binary
            return content
            
        except HttpError as e:
            self.logger.error(f"Drive API error reading file {file_id}: {e}")
            raise
    
    async def write_file(self, file_id: str, content: Union[str, bytes], mode: str = 'overwrite') -> DriveFile:
        """Write content to existing file."""
        try:
            # Get current file info
            file_meta = self.service.files().get(fileId=file_id, fields="mimeType,name,parents").execute()
            mime_type = file_meta.get('mimeType', '')
            
            # Handle Google Workspace files (can't directly write, need to export/import)
            if mime_type in EXPORT_MIME_TYPES:
                # For Google Docs/Sheets/Slides, we'd need to use batchUpdate API
                # For now, raise informative error
                raise ValueError(
                    f"Cannot directly write to Google Workspace file ({mime_type}). "
                    f"Use export/import workflow or batchUpdate API."
                )
            
            # Prepare media
            if isinstance(content, str):
                media = MediaIoBaseUpload(
                    io.BytesIO(content.encode('utf-8')),
                    mimetype=mime_type or 'text/plain',
                    resumable=True
                )
            else:
                media = MediaIoBaseUpload(
                    io.BytesIO(content),
                    mimetype=mime_type or 'application/octet-stream',
                    resumable=True
                )
            
            # Update file
            updated = self.service.files().update(
                fileId=file_id,
                media_body=media,
                fields="id,name,mimeType,size,parents,modifiedTime,webViewLink"
            ).execute()
            
            # Clear cache for parent folders
            for parent in file_meta.get('parents', []):
                self._clear_cache(parent)
            
            return DriveFile(
                id=updated['id'],
                name=updated['name'],
                mime_type=updated['mimeType'],
                size=int(updated.get('size', 0)) if updated.get('size') else None,
                parents=updated.get('parents', []),
                modified_time=updated.get('modifiedTime'),
                web_view_link=updated.get('webViewLink'),
                is_folder=False,
                is_google_workspace=False
            )
            
        except HttpError as e:
            self.logger.error(f"Drive API error writing file {file_id}: {e}")
            raise
    
    async def search_files(self, query: str, page_size: int = 100) -> List[DriveFile]:
        """Search files by query string."""
        try:
            q = f"({query}) and trashed=false"
            results = self.service.files().list(
                q=q,
                pageSize=page_size,
                fields="files(id,name,mimeType,size,parents,modifiedTime,webViewLink)",
                orderBy="modifiedTime desc"
            ).execute()
            
            files = []
            for f in results.get('files', []):
                is_folder = f.get('mimeType') == 'application/vnd.google-apps.folder'
                is_gw = f.get('mimeType', '').startswith('application/vnd.google-apps.')
                files.append(DriveFile(
                    id=f['id'],
                    name=f['name'],
                    mime_type=f['mimeType'],
                    size=int(f.get('size', 0)) if f.get('size') else None,
                    parents=f.get('parents', []),
                    modified_time=f.get('modifiedTime'),
                    web_view_link=f.get('webViewLink'),
                    is_folder=is_folder,
                    is_google_workspace=is_gw and not is_folder
                ))
            return files
            
        except HttpError as e:
            self.logger.error(f"Drive API error searching files: {e}")
            raise
    
    async def download_file(self, file_id: str, local_path: Optional[str] = None) -> str:
        """Download file to local path."""
        try:
            # Get file metadata
            file_meta = self.service.files().get(fileId=file_id, fields="name,mimeType,size").execute()
            name = file_meta.get('name', 'unknown')
            mime_type = file_meta.get('mimeType', '')
            size = int(file_meta.get('size', 0)) if file_meta.get('size') else 0
            
            # Determine local path
            if local_path is None:
                local_path = os.path.join(os.getcwd(), name)
            
            local_path = Path(local_path).resolve()
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Handle Google Workspace export
            if mime_type in EXPORT_MIME_TYPES:
                export_mime = EXPORT_MIME_TYPES[mime_type]
                request = self.service.files().export_media(fileId=file_id, mimeType=export_mime)
                content = request.execute()
                if isinstance(content, bytes):
                    local_path.write_bytes(content)
                else:
                    local_path.write_text(content, encoding='utf-8')
            else:
                # Regular download
                request = self.service.files().get_media(fileId=file_id)
                downloader = MediaIoBaseDownload(
                    io.FileIO(local_path, 'wb'),
                    request
                )
                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    if status:
                        self.logger.debug(f"Download {int(status.progress() * 100)}%")
            
            self.logger.info(f"Downloaded {name} to {local_path}")
            return str(local_path)
            
        except HttpError as e:
            self.logger.error(f"Drive API error downloading file {file_id}: {e}")
            raise
    
    async def upload_file(self, local_path: str, folder_id: str = 'root', name: Optional[str] = None) -> DriveFile:
        """Upload local file to Drive."""
        try:
            local_path = Path(local_path).resolve()
            if not local_path.exists():
                raise FileNotFoundError(f"Local file not found: {local_path}")
            
            file_name = name or local_path.name
            file_size = local_path.stat().st_size
            
            # Detect MIME type
            import mimetypes
            mime_type, _ = mimetypes.guess_type(str(local_path))
            if not mime_type:
                mime_type = 'application/octet-stream'
            
            # Prepare metadata
            file_metadata = {
                'name': file_name,
                'parents': [folder_id] if folder_id != 'root' else []
            }
            
            # Upload
            media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True)
            file = self.service.files().create(
                body=file_metadata,
                media_body=media,
                fields="id,name,mimeType,size,parents,modifiedTime,webViewLink"
            ).execute()
            
            # Clear cache for folder
            self._clear_cache(folder_id)
            
            self.logger.info(f"Uploaded {file_name} ({file_size} bytes) to folder {folder_id}")
            return DriveFile(
                id=file['id'],
                name=file['name'],
                mime_type=file['mimeType'],
                size=int(file.get('size', 0)) if file.get('size') else None,
                parents=file.get('parents', []),
                modified_time=file.get('modifiedTime'),
                web_view_link=file.get('webViewLink'),
                is_folder=False,
                is_google_workspace=False
            )
            
        except HttpError as e:
            self.logger.error(f"Drive API error uploading file: {e}")
            raise
    
    async def create_folder(self, name: str, parent_id: str = 'root') -> DriveFile:
        """Create a new folder."""
        try:
            file_metadata = {
                'name': name,
                'mimeType': 'application/vnd.google-apps.folder',
                'parents': [parent_id] if parent_id != 'root' else []
            }
            
            folder = self.service.files().create(
                body=file_metadata,
                fields="id,name,mimeType,parents,modifiedTime,webViewLink"
            ).execute()
            
            # Clear cache for parent
            self._clear_cache(parent_id)
            
            self.logger.info(f"Created folder {name} in {parent_id}")
            return DriveFile(
                id=folder['id'],
                name=folder['name'],
                mime_type=folder['mimeType'],
                size=None,
                parents=folder.get('parents', []),
                modified_time=folder.get('modifiedTime'),
                web_view_link=folder.get('webViewLink'),
                is_folder=True,
                is_google_workspace=False
            )
            
        except HttpError as e:
            self.logger.error(f"Drive API error creating folder: {e}")
            raise
    
    async def delete_file(self, file_id: str) -> bool:
        """Delete file/folder (move to trash)."""
        try:
            # Get parents first for cache clearing
            file_meta = self.service.files().get(fileId=file_id, fields="parents").execute()
            parents = file_meta.get('parents', [])
            
            # Move to trash
            self.service.files().update(fileId=file_id, body={'trashed': True}).execute()
            
            # Clear cache for parents
            for parent in parents:
                self._clear_cache(parent)
            
            self.logger.info(f"Deleted file {file_id}")
            return True
            
        except HttpError as e:
            self.logger.error(f"Drive API error deleting file {file_id}: {e}")
            raise
    
    async def share_file(
        self, 
        file_id: str, 
        role: str, 
        type: str, 
        email: Optional[str] = None,
        domain: Optional[str] = None
    ) -> str:
        """Share file with permissions."""
        try:
            permission = {'role': role, 'type': type}
            if email:
                permission['emailAddress'] = email
            if domain:
                permission['domain'] = domain
            
            result = self.service.permissions().create(
                fileId=file_id,
                body=permission,
                fields="id"
            ).execute()
            
            self.logger.info(f"Shared file {file_id} with {type}:{email or domain} as {role}")
            return result['id']
            
        except HttpError as e:
            self.logger.error(f"Drive API error sharing file {file_id}: {e}")
            raise
    
    async def get_changes(self, page_token: Optional[str] = None) -> Dict[str, Any]:
        """Get changes since page token."""
        try:
            if page_token is None:
                # Get start page token
                start_token = self.service.changes().getStartPageToken().execute()
                page_token = start_token['startPageToken']
            
            results = self.service.changes().list(
                pageToken=page_token,
                fields="changes(file(id,name,mimeType,size,parents,modifiedTime,webViewLink,trashed)),newStartPageToken",
                includeRemoved=True,
                spaces="drive"
            ).execute()
            
            changes = []
            for change in results.get('changes', []):
                file_data = change.get('file')
                if file_data:
                    is_folder = file_data.get('mimeType') == 'application/vnd.google-apps.folder'
                    is_gw = file_data.get('mimeType', '').startswith('application/vnd.google-apps.')
                    changes.append({
                        'file': DriveFile(
                            id=file_data['id'],
                            name=file_data['name'],
                            mime_type=file_data['mimeType'],
                            size=int(file_data.get('size', 0)) if file_data.get('size') else None,
                            parents=file_data.get('parents', []),
                            modified_time=file_data.get('modifiedTime'),
                            web_view_link=file_data.get('webViewLink'),
                            is_folder=is_folder,
                            is_google_workspace=is_gw and not is_folder
                        ).to_dict(),
                        'removed': change.get('removed', False),
                        'time': change.get('time')
                    })
            
            return {
                'changes': changes,
                'new_page_token': results.get('newStartPageToken')
            }
            
        except HttpError as e:
            self.logger.error(f"Drive API error getting changes: {e}")
            raise


# ==================== MCP Server ====================

class GoogleDriveMCPServer(MCPServerBase):
    """Google Drive MCP Server implementation."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.provider: Optional[GoogleDriveProvider] = None
        self._initialized = False
    
    async def initialize(self) -> Dict[str, Any]:
        """Initialize server and Google Drive provider."""
        self._state = self._state.INITIALIZING
        self._logger.info(f"Initializing {self.name} v{self.version}")
        
        try:
            # Initialize provider
            self.provider = GoogleDriveProvider(self._logger)
            await self.provider.initialize()
            
            # Register capabilities
            await self._register_all_capabilities()
            
            self._initialized = True
            self._state = self._state.STARTED
            self._logger.info(f"{self.name} initialized successfully")
            
            return {
                "protocolVersion": "2024-11-05",
                "capabilities": self._capabilities.to_dict(),
                "serverInfo": {
                    "name": self.name,
                    "version": self.version,
                }
            }
        except Exception as e:
            self._state = self._state.ERROR
            self._logger.error(f"Initialization failed: {e}")
            raise
    
    async def register_tools(self):
        """Register all Google Drive tools."""
        
        @self.tool(
            "gdrive_list",
            "List files in a Google Drive folder",
            {
                "type": "object",
                "properties": {
                    "folder_id": {"type": "string", "description": "Folder ID to list (default: root)", "default": "root"},
                    "page_size": {"type": "integer", "description": "Maximum number of files to return (default: 100)", "default": 100},
                    "query": {"type": "string", "description": "Additional search query (e.g., 'mimeType=\"image/png\"')"}
                }
            }
        )
        async def gdrive_list(args: Dict[str, Any]) -> str:
            folder_id = args.get("folder_id", "root")
            page_size = args.get("page_size", 100)
            query = args.get("query", "")
            
            try:
                files = await self.provider.list_files(folder_id, page_size, query)
                return json.dumps({
                    "files": [f.to_dict() for f in files],
                    "count": len(files),
                    "folder_id": folder_id
                }, indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_list error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_read",
            "Read file content from Google Drive (auto-exports Google Workspace files)",
            {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string", "description": "File ID to read"},
                    "export_format": {"type": "string", "description": "Export format for Google Workspace files (text/plain, text/csv, application/pdf, image/png)"}
                },
                "required": ["file_id"]
            }
        )
        async def gdrive_read(args: Dict[str, Any]) -> str:
            file_id = args.get("file_id")
            export_format = args.get("export_format")
            
            if not file_id:
                return "DITOLAK: file_id is required"
            
            try:
                content = await self.provider.read_file(file_id, export_format)
                if isinstance(content, bytes):
                    # Return base64 for binary content
                    import base64
                    return json.dumps({
                        "content_base64": base64.b64encode(content).decode(),
                        "encoding": "base64",
                        "size": len(content)
                    }, indent=2)
                return json.dumps({
                    "content": content,
                    "encoding": "utf-8",
                    "size": len(content)
                }, indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_read error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_write",
            "Write content to a Google Drive file",
            {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string", "description": "File ID to write"},
                    "content": {"type": "string", "description": "Content to write (text)"},
                    "mode": {"type": "string", "description": "Write mode (overwrite, append)", "default": "overwrite", "enum": ["overwrite", "append"]}
                },
                "required": ["file_id", "content"]
            }
        )
        async def gdrive_write(args: Dict[str, Any]) -> str:
            file_id = args.get("file_id")
            content = args.get("content", "")
            mode = args.get("mode", "overwrite")
            
            if not file_id:
                return "DITOLAK: file_id is required"
            
            try:
                # Handle append mode
                if mode == "append":
                    existing = await self.provider.read_file(file_id)
                    if isinstance(existing, bytes):
                        return "DITOLAK: Cannot append to binary file"
                    content = existing + content
                
                result = await self.provider.write_file(file_id, content)
                return json.dumps(result.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_write error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_search",
            "Search Google Drive files by query",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (e.g., 'name contains \"report\"', 'mimeType=\"application/pdf\"')"},
                    "page_size": {"type": "integer", "description": "Maximum results (default: 100)", "default": 100}
                },
                "required": ["query"]
            }
        )
        async def gdrive_search(args: Dict[str, Any]) -> str:
            query = args.get("query", "")
            page_size = args.get("page_size", 100)
            
            if not query:
                return "DITOLAK: query is required"
            
            try:
                files = await self.provider.search_files(query, page_size)
                return json.dumps({
                    "files": [f.to_dict() for f in files],
                    "count": len(files),
                    "query": query
                }, indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_search error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_download",
            "Download file from Google Drive to local path",
            {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string", "description": "File ID to download"},
                    "local_path": {"type": "string", "description": "Local path to save file (optional, defaults to current directory)"}
                },
                "required": ["file_id"]
            }
        )
        async def gdrive_download(args: Dict[str, Any]) -> str:
            file_id = args.get("file_id")
            local_path = args.get("local_path")
            
            if not file_id:
                return "DITOLAK: file_id is required"
            
            try:
                saved_path = await self.provider.download_file(file_id, local_path)
                return json.dumps({
                    "success": True,
                    "local_path": saved_path,
                    "file_id": file_id
                }, indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_download error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_upload",
            "Upload local file to Google Drive",
            {
                "type": "object",
                "properties": {
                    "local_path": {"type": "string", "description": "Local file path to upload"},
                    "folder_id": {"type": "string", "description": "Destination folder ID (default: root)", "default": "root"},
                    "name": {"type": "string", "description": "File name in Drive (optional, defaults to local filename)"}
                },
                "required": ["local_path"]
            }
        )
        async def gdrive_upload(args: Dict[str, Any]) -> str:
            local_path = args.get("local_path")
            folder_id = args.get("folder_id", "root")
            name = args.get("name")
            
            if not local_path:
                return "DITOLAK: local_path is required"
            
            try:
                result = await self.provider.upload_file(local_path, folder_id, name)
                return json.dumps(result.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_upload error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_mkdir",
            "Create a new folder in Google Drive",
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Folder name"},
                    "parent_id": {"type": "string", "description": "Parent folder ID (default: root)", "default": "root"}
                },
                "required": ["name"]
            }
        )
        async def gdrive_mkdir(args: Dict[str, Any]) -> str:
            name = args.get("name", "")
            parent_id = args.get("parent_id", "root")
            
            if not name:
                return "DITOLAK: name is required"
            
            try:
                result = await self.provider.create_folder(name, parent_id)
                return json.dumps(result.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_mkdir error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_delete",
            "Delete (trash) a file or folder in Google Drive",
            {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string", "description": "File/folder ID to delete"}
                },
                "required": ["file_id"]
            }
        )
        async def gdrive_delete(args: Dict[str, Any]) -> str:
            file_id = args.get("file_id")
            
            if not file_id:
                return "DITOLAK: file_id is required"
            
            try:
                success = await self.provider.delete_file(file_id)
                return json.dumps({
                    "success": success,
                    "file_id": file_id
                }, indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_delete error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_share",
            "Share a Google Drive file with permissions",
            {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string", "description": "File ID to share"},
                    "role": {"type": "string", "description": "Permission role", "enum": ["owner", "organizer", "fileOrganizer", "writer", "commenter", "reader"]},
                    "type": {"type": "string", "description": "Permission type", "enum": ["user", "group", "domain", "anyone"]},
                    "email": {"type": "string", "description": "Email address (for user/group type)"},
                    "domain": {"type": "string", "description": "Domain (for domain type)"}
                },
                "required": ["file_id", "role", "type"]
            }
        )
        async def gdrive_share(args: Dict[str, Any]) -> str:
            file_id = args.get("file_id")
            role = args.get("role")
            perm_type = args.get("type")
            email = args.get("email")
            domain = args.get("domain")
            
            if not all([file_id, role, perm_type]):
                return "DITOLAK: file_id, role, and type are required"
            
            if perm_type in ('user', 'group') and not email:
                return "DITOLAK: email required for user/group type"
            if perm_type == 'domain' and not domain:
                return "DITOLAK: domain required for domain type"
            
            try:
                perm_id = await self.provider.share_file(file_id, role, perm_type, email, domain)
                return json.dumps({
                    "success": True,
                    "permission_id": perm_id,
                    "file_id": file_id,
                    "role": role,
                    "type": perm_type
                }, indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_share error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "gdrive_changes",
            "Get changes in Google Drive since a page token",
            {
                "type": "object",
                "properties": {
                    "page_token": {"type": "string", "description": "Page token from previous call (optional, gets start token if not provided)"}
                }
            }
        )
        async def gdrive_changes(args: Dict[str, Any]) -> str:
            page_token = args.get("page_token")
            
            try:
                result = await self.provider.get_changes(page_token)
                return json.dumps(result, indent=2)
            except Exception as e:
                self._logger.error(f"gdrive_changes error: {e}")
                return f"gagal: {str(e)}"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8030)
    parser.add_argument("--credentials", help="Path to credentials.json")
    parser.add_argument("--token", help="Path to token.json")
    args = parser.parse_args()
    
    # Set environment variables if provided
    if args.credentials:
        os.environ['GOOGLE_DRIVE_CREDENTIALS_JSON'] = Path(args.credentials).read_text()
    if args.token:
        os.environ['GOOGLE_DRIVE_TOKEN_JSON'] = Path(args.token).read_text()
    
    server = GoogleDriveMCPServer(
        name="google-drive-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    asyncio.run(run_server(server))