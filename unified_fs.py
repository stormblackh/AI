#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Filesystem Abstraction - Abstract interface for multiple storage backends.

Supports schemes:
- file://  - Local filesystem (via existing swarm_mcp tools)
- gdrive:// - Google Drive (via google_drive_mcp)
- s3://    - AWS S3 (via boto3)
- http://  - HTTP/HTTPS read-only (via swarm_http)
- https:// - HTTPS read-only (via swarm_http)

Usage:
    fs = UnifiedFS()
    fs.register('file', LocalFSProvider())
    fs.register('gdrive', GoogleDriveProvider())
    
    # List files
    files = fs.list('gdrive://folder_id/')
    
    # Read file
    content = fs.read('gdrive://file_id')
    
    # Write file
    fs.write('gdrive://folder_id/new_file.txt', 'Hello World')
    
    # Copy between providers
    fs.copy('file:///local/file.txt', 'gdrive://folder_id/file.txt')
"""
import os
import sys
import asyncio
import json
import mimetypes
import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, BinaryIO
from urllib.parse import urlparse, parse_qs
import io

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Try to import swarm_mcp for local operations
try:
    from swarm_mcp import swarm_read_file, swarm_write_file, swarm_edit_file, swarm_list_dir, swarm_glob, swarm_shell
    _SWARM_MCP_AVAILABLE = True
except ImportError:
    _SWARM_MCP_AVAILABLE = False

# Try to import Google Drive provider
try:
    from mcp_servers.google_drive_mcp.google_drive_mcp import GoogleDriveProvider, DriveFile
    _GDRIVE_AVAILABLE = True
except ImportError:
    _GDRIVE_AVAILABLE = False

# Try to import boto3 for S3
try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
    _BOTO3_AVAILABLE = True
except ImportError:
    _BOTO3_AVAILABLE = False


# ==================== Data Classes ====================

@dataclass
class FileInfo:
    """Unified file information across all providers."""
    path: str                    # Full path including scheme (e.g., gdrive://folder_id/file.txt)
    name: str                    # File/folder name
    size: Optional[int] = None   # File size in bytes (None for folders)
    mime_type: Optional[str] = None  # MIME type
    modified_time: Optional[str] = None  # ISO format timestamp
    is_dir: bool = False         # True if directory
    provider_scheme: str = ""    # Scheme: file, gdrive, s3, http
    metadata: Dict[str, Any] = field(default_factory=dict)  # Provider-specific metadata
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'path': self.path,
            'name': self.name,
            'size': self.size,
            'mimeType': self.mime_type,
            'modifiedTime': self.modified_time,
            'isDir': self.is_dir,
            'providerScheme': self.provider_scheme,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FileInfo':
        return cls(
            path=data.get('path', ''),
            name=data.get('name', ''),
            size=data.get('size'),
            mime_type=data.get('mimeType'),
            modified_time=data.get('modifiedTime'),
            is_dir=data.get('isDir', False),
            provider_scheme=data.get('providerScheme', ''),
            metadata=data.get('metadata', {})
        )


@dataclass
class FSProvider(ABC):
    """Abstract base class for filesystem providers."""
    scheme: str = ""
    
    @abstractmethod
    async def list(self, path: str) -> List[FileInfo]:
        """List files in a directory."""
        pass
    
    @abstractmethod
    async def read(self, path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
        """Read file content."""
        pass
    
    @abstractmethod
    async def write(self, path: str, content: Union[str, bytes], mode: str = 'overwrite') -> FileInfo:
        """Write content to file."""
        pass
    
    @abstractmethod
    async def stat(self, path: str) -> FileInfo:
        """Get file/folder metadata."""
        pass
    
    @abstractmethod
    async def search(self, path: str, query: str) -> List[FileInfo]:
        """Search files in path matching query."""
        pass
    
    @abstractmethod
    async def mkdir(self, path: str) -> FileInfo:
        """Create directory."""
        pass
    
    @abstractmethod
    async def delete(self, path: str) -> bool:
        """Delete file or directory."""
        pass
    
    @abstractmethod
    async def copy(self, src: str, dst: str) -> FileInfo:
        """Copy file from src to dst (can be cross-provider)."""
        pass
    
    @abstractmethod
    async def move(self, src: str, dst: str) -> FileInfo:
        """Move file from src to dst (can be cross-provider)."""
        pass
    
    def _parse_path(self, path: str) -> Dict[str, Any]:
        """Parse a path like gdrive://folder_id/file.txt into components."""
        parsed = urlparse(path)
        return {
            'scheme': parsed.scheme,
            'netloc': parsed.netloc,  # folder_id or bucket
            'path': parsed.path.lstrip('/'),  # file path within
            'query': parse_qs(parsed.query),
            'full_path': path
        }


# ==================== Local Filesystem Provider ====================

class LocalFSProvider(FSProvider):
    """Local filesystem provider using swarm_mcp tools."""
    
    scheme = "file"
    
    def __init__(self, root: Optional[str] = None):
        self.root = Path(root or os.getcwd()).resolve()
        self.logger = logging.getLogger("unified_fs.local")
    
    def _parse_path(self, path: str) -> Dict[str, Any]:
        """Parse a path like file:///absolute/path or file://relative/path"""
        parsed = urlparse(path)
        # For file:// scheme, the path can be absolute (/mnt/...) or relative
        full_path = parsed.path
        if full_path.startswith('/'):
            # Absolute path - use as-is
            return {
                'scheme': parsed.scheme,
                'netloc': '',
                'path': full_path,
                'query': parse_qs(parsed.query),
                'full_path': path,
                'is_absolute': True
            }
        else:
            # Relative path - resolve relative to root
            return {
                'scheme': parsed.scheme,
                'netloc': '',
                'path': full_path.lstrip('/'),
                'query': parse_qs(parsed.query),
                'full_path': path,
                'is_absolute': False
            }
    
    def _resolve_path(self, path: str) -> Path:
        """Resolve path relative to root or as absolute."""
        parsed = self._parse_path(path)
        
        if parsed.get('is_absolute', False):
            # Absolute path - use directly
            full_path = Path(parsed['path']).resolve()
        else:
            # Relative path - resolve relative to root
            rel_path = parsed['path']
            if not rel_path:
                return self.root
            full_path = (self.root / rel_path).resolve()
            # Security check
            try:
                full_path.relative_to(self.root)
            except ValueError:
                raise ValueError(f"Path '{path}' escapes root directory")
        
        return full_path
    
    def _make_file_info(self, path: Path, rel_path: str) -> FileInfo:
        """Create FileInfo from Path object."""
        stat = path.stat()
        mime_type, _ = mimetypes.guess_type(str(path))
        return FileInfo(
            path=f"file://{rel_path}",
            name=path.name,
            size=stat.st_size if path.is_file() else None,
            mime_type=mime_type,
            modified_time=datetime.fromtimestamp(stat.st_mtime).isoformat(),
            is_dir=path.is_dir(),
            provider_scheme="file",
            metadata={
                'absolute_path': str(path),
                'mode': oct(stat.st_mode),
                'uid': stat.st_uid,
                'gid': stat.st_gid
            }
        )
    
    async def list(self, path: str) -> List[FileInfo]:
        parsed = self._parse_path(path)
        target = self._resolve_path(path)
        
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        
        files = []
        for entry in target.iterdir():
            rel = entry.relative_to(self.root)
            files.append(self._make_file_info(entry, str(rel)))
        
        return files
    
    async def read(self, path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
        target = self._resolve_path(path)
        
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        if target.is_dir():
            raise IsADirectoryError(f"Is a directory: {path}")
        
        if encoding:
            return target.read_text(encoding=encoding)
        return target.read_bytes()
    
    async def write(self, path: str, content: Union[str, bytes], mode: str = 'overwrite') -> FileInfo:
        target = self._resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        
        if mode == 'append' and target.exists():
            if isinstance(content, str):
                existing = target.read_text(encoding='utf-8')
                content = existing + content
            else:
                existing = target.read_bytes()
                content = existing + content
        
        if isinstance(content, str):
            target.write_text(content, encoding='utf-8')
        else:
            target.write_bytes(content)
        
        rel = target.relative_to(self.root)
        return self._make_file_info(target, str(rel))
    
    async def stat(self, path: str) -> FileInfo:
        target = self._resolve_path(path)
        
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        
        rel = target.relative_to(self.root)
        return self._make_file_info(target, str(rel))
    
    async def search(self, path: str, query: str) -> List[FileInfo]:
        """Search using glob pattern or content search."""
        target = self._resolve_path(path)
        results = []
        
        # Try glob pattern first
        try:
            for entry in target.rglob(query):
                if entry.is_file():
                    rel = entry.relative_to(self.root)
                    results.append(self._make_file_info(entry, str(rel)))
            if results:
                return results
        except Exception:
            pass
        
        # Fallback to content search (grep)
        import subprocess
        try:
            cmd = ['grep', '-r', '-l', query, str(target)]
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            stdout, _ = await proc.communicate()
            for line in stdout.decode().strip().split('\n'):
                if line:
                    entry = Path(line)
                    if entry.is_file():
                        rel = entry.relative_to(self.root)
                        results.append(self._make_file_info(entry, str(rel)))
        except Exception:
            pass
        
        return results
    
    async def mkdir(self, path: str) -> FileInfo:
        target = self._resolve_path(path)
        target.mkdir(parents=True, exist_ok=True)
        rel = target.relative_to(self.root)
        return self._make_file_info(target, str(rel))
    
    async def delete(self, path: str) -> bool:
        target = self._resolve_path(path)
        
        if not target.exists():
            return False
        
        if target.is_dir():
            import shutil
            shutil.rmtree(target)
        else:
            target.unlink()
        
        return True
    
    async def copy(self, src: str, dst: str) -> FileInfo:
        src_path = self._resolve_path(src)
        dst_path = self._resolve_path(dst)
        
        if not src_path.exists():
            raise FileNotFoundError(f"Source not found: {src}")
        
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        
        if src_path.is_dir():
            import shutil
            shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
        else:
            import shutil
            shutil.copy2(src_path, dst_path)
        
        rel = dst_path.relative_to(self.root)
        return self._make_file_info(dst_path, str(rel))
    
    async def move(self, src: str, dst: str) -> FileInfo:
        src_path = self._resolve_path(src)
        dst_path = self._resolve_path(dst)
        
        if not src_path.exists():
            raise FileNotFoundError(f"Source not found: {src}")
        
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.rename(dst_path)
        
        rel = dst_path.relative_to(self.root)
        return self._make_file_info(dst_path, str(rel))


# ==================== Google Drive Provider ====================

class GoogleDriveFSProvider(FSProvider):
    """Google Drive filesystem provider."""
    
    scheme = "gdrive"
    
    def __init__(self, credentials_json: Optional[str] = None, token_json: Optional[str] = None):
        self.logger = logging.getLogger("unified_fs.gdrive")
        self.provider: Optional[GoogleDriveProvider] = None
        self._credentials_json = credentials_json
        self._token_json = token_json
        self._initialized = False
    
    async def _ensure_initialized(self):
        if not self._initialized:
            if not _GDRIVE_AVAILABLE:
                raise RuntimeError("Google Drive provider not available. Install google-api-python-client")
            self.provider = GoogleDriveProvider(self.logger)
            await self.provider.initialize(self._credentials_json, self._token_json)
            self._initialized = True
    
    def _parse_gdrive_path(self, path: str) -> Dict[str, str]:
        """Parse gdrive://folder_id/path/to/file"""
        parsed = urlparse(path)
        # netloc is folder_id or file_id
        # path is additional path components
        parts = parsed.path.lstrip('/').split('/')
        return {
            'folder_id': parsed.netloc or 'root',
            'file_path': '/'.join(parts) if parts and parts[0] else '',
            'full_id': parsed.netloc
        }
    
    def _make_file_info(self, drive_file: DriveFile, base_path: str = "") -> FileInfo:
        """Convert DriveFile to FileInfo."""
        full_path = f"gdrive://{drive_file.id}"
        if base_path:
            full_path = f"gdrive://{base_path}/{drive_file.name}"
        
        return FileInfo(
            path=full_path,
            name=drive_file.name,
            size=drive_file.size,
            mime_type=drive_file.mime_type,
            modified_time=drive_file.modified_time,
            is_dir=drive_file.is_folder,
            provider_scheme="gdrive",
            metadata={
                'drive_id': drive_file.id,
                'parents': drive_file.parents,
                'web_view_link': drive_file.web_view_link,
                'is_google_workspace': drive_file.is_google_workspace
            }
        )
    
    async def list(self, path: str) -> List[FileInfo]:
        await self._ensure_initialized()
        parsed = self._parse_gdrive_path(path)
        folder_id = parsed['folder_id']
        
        files = await self.provider.list_files(folder_id)
        return [self._make_file_info(f, folder_id) for f in files]
    
    async def read(self, path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
        await self._ensure_initialized()
        parsed = self._parse_gdrive_path(path)
        file_id = parsed['full_id']
        
        if parsed['file_path']:
            # Need to resolve path to file_id
            # For now, assume netloc is file_id
            pass
        
        content = await self.provider.read_file(file_id)
        if isinstance(content, bytes) and encoding:
            return content.decode(encoding, errors='replace')
        return content
    
    async def write(self, path: str, content: Union[str, bytes], mode: str = 'overwrite') -> FileInfo:
        await self._ensure_initialized()
        parsed = self._parse_gdrive_path(path)
        file_id = parsed['full_id']
        
        if mode == 'append':
            existing = await self.provider.read_file(file_id)
            if isinstance(existing, bytes):
                raise ValueError("Cannot append to binary file")
            content = existing + (content if isinstance(content, str) else content.decode('utf-8'))
        
        drive_file = await self.provider.write_file(file_id, content)
        return self._make_file_info(drive_file)
    
    async def stat(self, path: str) -> FileInfo:
        await self._ensure_initialized()
        parsed = self._parse_gdrive_path(path)
        file_id = parsed['full_id']
        
        # Get file metadata
        file_meta = self.provider.service.files().get(
            fileId=file_id,
            fields="id,name,mimeType,size,parents,modifiedTime,webViewLink"
        ).execute()
        
        is_folder = file_meta.get('mimeType') == 'application/vnd.google-apps.folder'
        is_gw = file_meta.get('mimeType', '').startswith('application/vnd.google-apps.')
        
        drive_file = DriveFile(
            id=file_meta['id'],
            name=file_meta['name'],
            mime_type=file_meta['mimeType'],
            size=int(file_meta.get('size', 0)) if file_meta.get('size') else None,
            parents=file_meta.get('parents', []),
            modified_time=file_meta.get('modifiedTime'),
            web_view_link=file_meta.get('webViewLink'),
            is_folder=is_folder,
            is_google_workspace=is_gw and not is_folder
        )
        
        return self._make_file_info(drive_file)
    
    async def search(self, path: str, query: str) -> List[FileInfo]:
        await self._ensure_initialized()
        files = await self.provider.search_files(query)
        return [self._make_file_info(f) for f in files]
    
    async def mkdir(self, path: str) -> FileInfo:
        await self._ensure_initialized()
        parsed = self._parse_gdrive_path(path)
        parent_id = parsed['folder_id']
        name = parsed['file_path'] or parsed['full_id']
        
        drive_file = await self.provider.create_folder(name, parent_id)
        return self._make_file_info(drive_file)
    
    async def delete(self, path: str) -> bool:
        await self._ensure_initialized()
        parsed = self._parse_gdrive_path(path)
        file_id = parsed['full_id']
        return await self.provider.delete_file(file_id)
    
    async def copy(self, src: str, dst: str) -> FileInfo:
        # Cross-provider copy: read from src, write to dst
        # This will be handled by UnifiedFS.copy()
        raise NotImplementedError("Cross-provider copy handled by UnifiedFS")
    
    async def move(self, src: str, dst: str) -> FileInfo:
        raise NotImplementedError("Cross-provider move handled by UnifiedFS")


# ==================== S3 Provider ====================

class S3FSProvider(FSProvider):
    """AWS S3 filesystem provider."""
    
    scheme = "s3"
    
    def __init__(self, aws_access_key_id: Optional[str] = None, 
                 aws_secret_access_key: Optional[str] = None,
                 region_name: str = 'us-east-1',
                 endpoint_url: Optional[str] = None):
        self.logger = logging.getLogger("unified_fs.s3")
        if not _BOTO3_AVAILABLE:
            raise RuntimeError("boto3 not installed. Run: pip install boto3")
        
        self.s3 = boto3.client(
            's3',
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name,
            endpoint_url=endpoint_url
        )
    
    def _parse_s3_path(self, path: str) -> Dict[str, str]:
        """Parse s3://bucket/key"""
        parsed = urlparse(path)
        bucket = parsed.netloc
        key = parsed.path.lstrip('/')
        return {'bucket': bucket, 'key': key}
    
    def _make_file_info(self, bucket: str, key: str, obj: Optional[Dict] = None) -> FileInfo:
        """Create FileInfo from S3 object."""
        if obj:
            size = obj.get('Size')
            modified = obj.get('LastModified')
            mime_type = obj.get('ContentType')
        else:
            size = None
            modified = None
            mime_type, _ = mimetypes.guess_type(key)
        
        is_dir = key.endswith('/')
        name = key.rstrip('/').split('/')[-1] if key else bucket
        
        return FileInfo(
            path=f"s3://{bucket}/{key}",
            name=name,
            size=size,
            mime_type=mime_type,
            modified_time=modified.isoformat() if modified else None,
            is_dir=is_dir,
            provider_scheme="s3",
            metadata={'bucket': bucket, 'key': key, 'etag': obj.get('ETag') if obj else None}
        )
    
    async def list(self, path: str) -> List[FileInfo]:
        parsed = self._parse_s3_path(path)
        bucket = parsed['bucket']
        prefix = parsed['key']
        
        if prefix and not prefix.endswith('/'):
            prefix += '/'
        
        paginator = self.s3.get_paginator('list_objects_v2')
        files = []
        
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter='/'):
            # Common prefixes = "directories"
            for prefix_obj in page.get('CommonPrefixes', []):
                files.append(self._make_file_info(bucket, prefix_obj['Prefix']))
            
            # Objects = files
            for obj in page.get('Contents', []):
                if obj['Key'] != prefix:  # Skip the "directory" itself
                    files.append(self._make_file_info(bucket, obj['Key'], obj))
        
        return files
    
    async def read(self, path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
        parsed = self._parse_s3_path(path)
        bucket = parsed['bucket']
        key = parsed['key']
        
        response = self.s3.get_object(Bucket=bucket, Key=key)
        content = response['Body'].read()
        
        if encoding:
            return content.decode(encoding, errors='replace')
        return content
    
    async def write(self, path: str, content: Union[str, bytes], mode: str = 'overwrite') -> FileInfo:
        parsed = self._parse_s3_path(path)
        bucket = parsed['bucket']
        key = parsed['key']
        
        if mode == 'append':
            try:
                existing = await self.read(path)
                content = (existing if isinstance(existing, str) else existing.decode('utf-8')) + \
                         (content if isinstance(content, str) else content.decode('utf-8'))
            except ClientError:
                pass  # File doesn't exist, treat as overwrite
        
        if isinstance(content, str):
            content_bytes = content.encode('utf-8')
        else:
            content_bytes = content
        
        mime_type, _ = mimetypes.guess_type(key)
        self.s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=content_bytes,
            ContentType=mime_type or 'application/octet-stream'
        )
        
        return self._make_file_info(bucket, key, {'Size': len(content_bytes)})
    
    async def stat(self, path: str) -> FileInfo:
        parsed = self._parse_s3_path(path)
        bucket = parsed['bucket']
        key = parsed['key']
        
        try:
            response = self.s3.head_object(Bucket=bucket, Key=key)
            return self._make_file_info(bucket, key, response)
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                raise FileNotFoundError(f"Object not found: {path}")
            raise
    
    async def search(self, path: str, query: str) -> List[FileInfo]:
        # S3 doesn't support native search, use prefix matching
        parsed = self._parse_s3_path(path)
        bucket = parsed['bucket']
        prefix = parsed['key']
        
        if prefix and not prefix.endswith('/'):
            prefix += '/'
        
        # Search by prefix (query treated as prefix)
        search_prefix = prefix + query
        
        paginator = self.s3.get_paginator('list_objects_v2')
        files = []
        
        for page in paginator.paginate(Bucket=bucket, Prefix=search_prefix):
            for obj in page.get('Contents', []):
                files.append(self._make_file_info(bucket, obj['Key'], obj))
        
        return files
    
    async def mkdir(self, path: str) -> FileInfo:
        parsed = self._parse_s3_path(path)
        bucket = parsed['bucket']
        key = parsed['key']
        
        if not key.endswith('/'):
            key += '/'
        
        self.s3.put_object(Bucket=bucket, Key=key, Body=b'')
        return self._make_file_info(bucket, key)
    
    async def delete(self, path: str) -> bool:
        parsed = self._parse_s3_path(path)
        bucket = parsed['bucket']
        key = parsed['key']
        
        try:
            if key.endswith('/'):
                # Delete "directory" - delete all objects with prefix
                paginator = self.s3.get_paginator('list_objects_v2')
                objects_to_delete = []
                for page in paginator.paginate(Bucket=bucket, Prefix=key):
                    for obj in page.get('Contents', []):
                        objects_to_delete.append({'Key': obj['Key']})
                
                if objects_to_delete:
                    self.s3.delete_objects(Bucket=bucket, Delete={'Objects': objects_to_delete})
            else:
                self.s3.delete_object(Bucket=bucket, Key=key)
            return True
        except ClientError:
            return False
    
    async def copy(self, src: str, dst: str) -> FileInfo:
        raise NotImplementedError("Cross-provider copy handled by UnifiedFS")
    
    async def move(self, src: str, dst: str) -> FileInfo:
        raise NotImplementedError("Cross-provider move handled by UnifiedFS")


# ==================== HTTP/HTTPS Provider (Read-only) ====================

class HTTPFSProvider(FSProvider):
    """HTTP/HTTPS read-only filesystem provider."""
    
    scheme = "http"
    
    def __init__(self):
        self.logger = logging.getLogger("unified_fs.http")
    
    async def list(self, path: str) -> List[FileInfo]:
        raise NotImplementedError("HTTP provider does not support directory listing")
    
    async def read(self, path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.get(path) as response:
                response.raise_for_status()
                content = await response.read()
                
                if encoding:
                    return content.decode(encoding, errors='replace')
                return content
    
    async def write(self, path: str, content: Union[str, bytes], mode: str = 'overwrite') -> FileInfo:
        raise NotImplementedError("HTTP provider is read-only")
    
    async def stat(self, path: str) -> FileInfo:
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.head(path) as response:
                response.raise_for_status()
                size = int(response.headers.get('Content-Length', 0))
                mime_type = response.headers.get('Content-Type')
                modified = response.headers.get('Last-Modified')
                
                name = path.split('/')[-1]
                
                return FileInfo(
                    path=path,
                    name=name,
                    size=size,
                    mime_type=mime_type,
                    modified_time=modified,
                    is_dir=False,
                    provider_scheme="http",
                    metadata={'headers': dict(response.headers)}
                )
    
    async def search(self, path: str, query: str) -> List[FileInfo]:
        raise NotImplementedError("HTTP provider does not support search")
    
    async def mkdir(self, path: str) -> FileInfo:
        raise NotImplementedError("HTTP provider is read-only")
    
    async def delete(self, path: str) -> bool:
        raise NotImplementedError("HTTP provider is read-only")
    
    async def copy(self, src: str, dst: str) -> FileInfo:
        raise NotImplementedError("Cross-provider copy handled by UnifiedFS")
    
    async def move(self, src: str, dst: str) -> FileInfo:
        raise NotImplementedError("Cross-provider move handled by UnifiedFS")


# HTTPS provider uses same implementation
class HTTPSFSProvider(HTTPFSProvider):
    scheme = "https"


# ==================== Unified Filesystem ====================

class UnifiedFS:
    """
    Unified filesystem abstraction supporting multiple storage backends.
    
    Usage:
        fs = UnifiedFS()
        fs.register('file', LocalFSProvider('/home/user'))
        fs.register('gdrive', GoogleDriveFSProvider())
        fs.register('s3', S3FSProvider())
        
        # List files
        files = fs.list('gdrive://folder_id/')
        
        # Read file (auto-detects scheme)
        content = fs.read('gdrive://file_id')
        
        # Write file
        fs.write('gdrive://folder_id/new.txt', 'Hello')
        
        # Cross-provider copy
        fs.copy('file:///local/file.txt', 'gdrive://folder_id/file.txt')
    """
    
    def __init__(self):
        self.providers: Dict[str, FSProvider] = {}
        self.logger = logging.getLogger("unified_fs")
        self._register_defaults()
    
    def _register_defaults(self):
        """Register default providers."""
        # Local filesystem
        self.register('file', LocalFSProvider())
        
        # HTTP/HTTPS (read-only)
        self.register('http', HTTPFSProvider())
        self.register('https', HTTPSFSProvider())
        
        # Google Drive (if available)
        if _GDRIVE_AVAILABLE:
            try:
                self.register('gdrive', GoogleDriveFSProvider())
            except Exception as e:
                self.logger.warning(f"Could not register Google Drive provider: {e}")
        
        # S3 (if available)
        if _BOTO3_AVAILABLE:
            try:
                self.register('s3', S3FSProvider())
            except Exception as e:
                self.logger.warning(f"Could not register S3 provider: {e}")
    
    def register(self, scheme: str, provider: FSProvider):
        """Register a filesystem provider for a scheme."""
        self.providers[scheme] = provider
        self.logger.info(f"Registered provider for scheme: {scheme}")
    
    def resolve(self, path: str) -> FSProvider:
        """Resolve path to provider."""
        parsed = urlparse(path)
        scheme = parsed.scheme or 'file'
        
        if scheme not in self.providers:
            raise ValueError(f"No provider registered for scheme: {scheme}")
        
        return self.providers[scheme]
    
    def _ensure_scheme(self, path: str) -> str:
        """Ensure path has a scheme prefix."""
        if '://' not in path:
            return f"file://{path}"
        return path
    
    # ==================== Public API ====================
    
    async def list(self, path: str) -> List[FileInfo]:
        """List files in a directory."""
        path = self._ensure_scheme(path)
        provider = self.resolve(path)
        return await provider.list(path)
    
    async def read(self, path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
        """Read file content."""
        path = self._ensure_scheme(path)
        provider = self.resolve(path)
        return await provider.read(path, encoding)
    
    async def write(self, path: str, content: Union[str, bytes], mode: str = 'overwrite') -> FileInfo:
        """Write content to file."""
        path = self._ensure_scheme(path)
        provider = self.resolve(path)
        return await provider.write(path, content, mode)
    
    async def stat(self, path: str) -> FileInfo:
        """Get file/folder metadata."""
        path = self._ensure_scheme(path)
        provider = self.resolve(path)
        return await provider.stat(path)
    
    async def search(self, path: str, query: str) -> List[FileInfo]:
        """Search files in path matching query."""
        path = self._ensure_scheme(path)
        provider = self.resolve(path)
        return await provider.search(path, query)
    
    async def mkdir(self, path: str) -> FileInfo:
        """Create directory."""
        path = self._ensure_scheme(path)
        provider = self.resolve(path)
        return await provider.mkdir(path)
    
    async def delete(self, path: str) -> bool:
        """Delete file or directory."""
        path = self._ensure_scheme(path)
        provider = self.resolve(path)
        return await provider.delete(path)
    
    async def copy(self, src: str, dst: str) -> FileInfo:
        """Copy file from src to dst (supports cross-provider)."""
        src = self._ensure_scheme(src)
        dst = self._ensure_scheme(dst)
        
        src_provider = self.resolve(src)
        dst_provider = self.resolve(dst)
        
        # Read from source
        content = await src_provider.read(src)
        
        # Write to destination
        return await dst_provider.write(dst, content)
    
    async def move(self, src: str, dst: str) -> FileInfo:
        """Move file from src to dst (supports cross-provider)."""
        # Copy then delete source
        result = await self.copy(src, dst)
        await self.delete(src)
        return result
    
    def get_supported_schemes(self) -> List[str]:
        """Get list of supported schemes."""
        return list(self.providers.keys())


# ==================== Convenience Functions ====================

# Global instance
_unified_fs: Optional[UnifiedFS] = None

def get_unified_fs() -> UnifiedFS:
    """Get global UnifiedFS instance."""
    global _unified_fs
    if _unified_fs is None:
        _unified_fs = UnifiedFS()
    return _unified_fs

async def fs_list(path: str) -> List[FileInfo]:
    """List files (convenience function)."""
    return await get_unified_fs().list(path)

async def fs_read(path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
    """Read file (convenience function)."""
    return await get_unified_fs().read(path, encoding)

async def fs_write(path: str, content: Union[str, bytes], mode: str = 'overwrite') -> FileInfo:
    """Write file (convenience function)."""
    return await get_unified_fs().write(path, content, mode)

async def fs_stat(path: str) -> FileInfo:
    """Stat file (convenience function)."""
    return await get_unified_fs().stat(path)

async def fs_search(path: str, query: str) -> List[FileInfo]:
    """Search files (convenience function)."""
    return await get_unified_fs().search(path, query)

async def fs_mkdir(path: str) -> FileInfo:
    """Create directory (convenience function)."""
    return await get_unified_fs().mkdir(path)

async def fs_delete(path: str) -> bool:
    """Delete file (convenience function)."""
    return await get_unified_fs().delete(path)

async def fs_copy(src: str, dst: str) -> FileInfo:
    """Copy file (convenience function)."""
    return await get_unified_fs().copy(src, dst)

async def fs_move(src: str, dst: str) -> FileInfo:
    """Move file (convenience function)."""
    return await get_unified_fs().move(src, dst)


# ==================== CLI for Testing ====================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Unified Filesystem CLI")
    parser.add_argument("command", choices=["list", "read", "write", "stat", "search", "mkdir", "delete", "copy", "move"])
    parser.add_argument("path", help="Path (with scheme: file://, gdrive://, s3://, http://)")
    parser.add_argument("dst", nargs="?", help="Destination path for copy/move")
    parser.add_argument("--content", help="Content for write")
    parser.add_argument("--query", help="Query for search")
    parser.add_argument("--encoding", default="utf-8", help="Encoding for read/write")
    
    args = parser.parse_args()
    
    fs = get_unified_fs()
    
    async def run():
        try:
            if args.command == "list":
                files = await fs.list(args.path)
                for f in files:
                    print(f"{'DIR' if f.is_dir else 'FILE'} {f.size or '-' :>10} {f.name}")
            
            elif args.command == "read":
                content = await fs.read(args.path, args.encoding)
                if isinstance(content, bytes):
                    print(f"Binary content ({len(content)} bytes)")
                else:
                    print(content)
            
            elif args.command == "write":
                if not args.content:
                    print("Error: --content required for write")
                    return
                result = await fs.write(args.path, args.content)
                print(f"Written: {result.path}")
            
            elif args.command == "stat":
                info = await fs.stat(args.path)
                print(json.dumps(info.to_dict(), indent=2))
            
            elif args.command == "search":
                if not args.query:
                    print("Error: --query required for search")
                    return
                files = await fs.search(args.path, args.query)
                for f in files:
                    print(f"{'DIR' if f.is_dir else 'FILE'} {f.size or '-' :>10} {f.name}")
            
            elif args.command == "mkdir":
                result = await fs.mkdir(args.path)
                print(f"Created: {result.path}")
            
            elif args.command == "delete":
                result = await fs.delete(args.path)
                print(f"Deleted: {result}")
            
            elif args.command == "copy":
                if not args.dst:
                    print("Error: destination path required")
                    return
                result = await fs.copy(args.path, args.dst)
                print(f"Copied to: {result.path}")
            
            elif args.command == "move":
                if not args.dst:
                    print("Error: destination path required")
                    return
                result = await fs.move(args.path, args.dst)
                print(f"Moved to: {result.path}")
        
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    
    asyncio.run(run())