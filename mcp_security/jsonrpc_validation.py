"""
Phase 34 - P34-T4: JSON-RPC Validation
Strict schema (JSON Schema 2020-12), payload cap (1MB), rate limit, reject malformed
Dependencies: jsonschema
"""
import json
import re
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Union, Callable
from collections import defaultdict, deque
from datetime import datetime
from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
import copy


# JSON-RPC 2.0 schemas (JSON Schema 2020-12)
JSONRPC_REQUEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["jsonrpc", "method"],
    "properties": {
        "jsonrpc": {"const": "2.0"},
        "method": {"type": "string", "pattern": "^[a-zA-Z_][a-zA-Z0-9_./-]*$", "maxLength": 256},
        "params": {
            "anyOf": [
                {"type": "object"},
                {"type": "array"},
                {"type": "null"}
            ]
        },
        "id": {
            "anyOf": [
                {"type": "string", "maxLength": 64},
                {"type": "number"},
                {"type": "null"}
            ]
        }
    },
    "additionalProperties": False,
    "maxProperties": 10
}

JSONRPC_RESPONSE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["jsonrpc"],
    "properties": {
        "jsonrpc": {"const": "2.0"},
        "result": {},
        "error": {
            "type": "object",
            "required": ["code", "message"],
            "properties": {
                "code": {"type": "integer"},
                "message": {"type": "string", "maxLength": 512},
                "data": {}
            },
            "additionalProperties": False
        },
        "id": {
            "anyOf": [
                {"type": "string", "maxLength": 64},
                {"type": "number"},
                {"type": "null"}
            ]
        }
    },
    "additionalProperties": False,
    "maxProperties": 6,
    "oneOf": [
        {"required": ["result"]},
        {"required": ["error"]}
    ]
}

JSONRPC_NOTIFICATION_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["jsonrpc", "method"],
    "properties": {
        "jsonrpc": {"const": "2.0"},
        "method": {"type": "string", "pattern": "^[a-zA-Z_][a-zA-Z0-9_./-]*$", "maxLength": 256},
        "params": {
            "anyOf": [
                {"type": "object"},
                {"type": "array"},
                {"type": "null"}
            ]
        }
    },
    "additionalProperties": False,
    "maxProperties": 3
}

# Method-specific schemas registry
METHOD_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "tools/list": {
        "request": {
            "type": "object",
            "properties": {
                "cursor": {"type": "string", "maxLength": 256}
            },
            "additionalProperties": False
        },
        "response": {
            "type": "object",
            "required": ["tools"],
            "properties": {
                "tools": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["name", "description", "inputSchema"],
                        "properties": {
                            "name": {"type": "string", "maxLength": 128},
                            "description": {"type": "string", "maxLength": 1024},
                            "inputSchema": {"type": "object"},
                            "annotations": {"type": "object"}
                        },
                        "additionalProperties": False
                    }
                },
                "nextCursor": {"type": "string", "maxLength": 256}
            },
            "additionalProperties": False
        }
    },
    "tools/call": {
        "request": {
            "type": "object",
            "required": ["name", "arguments"],
            "properties": {
                "name": {"type": "string", "maxLength": 128},
                "arguments": {"type": "object", "maxProperties": 50}
            },
            "additionalProperties": False
        },
        "response": {
            "type": "object",
            "required": ["content"],
            "properties": {
                "content": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["type"],
                        "properties": {
                            "type": {"type": "string", "enum": ["text", "image", "resource"]},
                            "text": {"type": "string"},
                            "data": {"type": "string"},
                            "mimeType": {"type": "string"},
                            "resource": {"type": "object"}
                        },
                        "additionalProperties": False
                    }
                },
                "isError": {"type": "boolean"}
            },
            "additionalProperties": False
        }
    },
    "resources/list": {
        "request": {
            "type": "object",
            "properties": {
                "cursor": {"type": "string", "maxLength": 256}
            },
            "additionalProperties": False
        },
        "response": {
            "type": "object",
            "required": ["resources"],
            "properties": {
                "resources": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["uri", "name"],
                        "properties": {
                            "uri": {"type": "string", "format": "uri", "maxLength": 2048},
                            "name": {"type": "string", "maxLength": 256},
                            "description": {"type": "string", "maxLength": 1024},
                            "mimeType": {"type": "string", "maxLength": 128}
                        },
                        "additionalProperties": False
                    }
                },
                "nextCursor": {"type": "string", "maxLength": 256}
            },
            "additionalProperties": False
        }
    },
    "prompts/list": {
        "request": {
            "type": "object",
            "properties": {
                "cursor": {"type": "string", "maxLength": 256}
            },
            "additionalProperties": False
        },
        "response": {
            "type": "object",
            "required": ["prompts"],
            "properties": {
                "prompts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["name", "description", "arguments"],
                        "properties": {
                            "name": {"type": "string", "maxLength": 128},
                            "description": {"type": "string", "maxLength": 1024},
                            "arguments": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["name", "description", "required"],
                                    "properties": {
                                        "name": {"type": "string", "maxLength": 64},
                                        "description": {"type": "string", "maxLength": 512},
                                        "required": {"type": "boolean"}
                                    },
                                    "additionalProperties": False
                                }
                            }
                        },
                        "additionalProperties": False
                    }
                },
                "nextCursor": {"type": "string", "maxLength": 256}
            },
            "additionalProperties": False
        }
    }
}


@dataclass
class RateLimitConfig:
    """Rate limiting configuration."""
    requests_per_second: float = 100.0
    burst: int = 200
    per_method: Dict[str, float] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Result of validation."""
    valid: bool
    errors: List[str] = field(default_factory=list)
    sanitized: Optional[Dict[str, Any]] = None


class JSONRPCValidator:
    """
    JSON-RPC 2.0 validator with strict schema validation, payload limits,
    rate limiting, and sanitization.
    
    Features:
    - JSON Schema 2020-12 validation
    - Payload size cap (1MB default)
    - Rate limiting (token bucket)
    - Malformed request rejection
    - Request/response sanitization
    - Method-specific schema validation
    """
    
    DEFAULT_MAX_PAYLOAD_SIZE = 1024 * 1024  # 1MB
    DEFAULT_MAX_DEPTH = 50
    DEFAULT_MAX_KEYS = 1000
    
    def __init__(
        self,
        max_payload_size: int = DEFAULT_MAX_PAYLOAD_SIZE,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_keys: int = DEFAULT_MAX_KEYS,
        rate_limit: Optional[RateLimitConfig] = None,
        custom_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        """
        Initialize JSON-RPC validator.
        
        Args:
            max_payload_size: Maximum payload size in bytes
            max_depth: Maximum JSON nesting depth
            max_keys: Maximum total keys in JSON object
            rate_limit: Rate limiting configuration
            custom_schemas: Additional method-specific schemas
        """
        self.max_payload_size = max_payload_size
        self.max_depth = max_depth
        self.max_keys = max_keys
        self.rate_limit = rate_limit or RateLimitConfig()
        
        # Compile validators
        self._request_validator = Draft202012Validator(JSONRPC_REQUEST_SCHEMA)
        self._response_validator = Draft202012Validator(JSONRPC_RESPONSE_SCHEMA)
        self._notification_validator = Draft202012Validator(JSONRPC_NOTIFICATION_SCHEMA)
        
        # Method-specific validators
        self._method_validators: Dict[str, Dict[str, Draft202012Validator]] = {}
        self._register_method_schemas(custom_schemas or {})
        
        # Rate limiting state (token bucket per client)
        self._rate_limit_state: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "tokens": float(self.rate_limit.burst),
            "last_update": time.time(),
        })
        self._rate_limit_lock = threading.Lock()
        
        # Statistics
        self._stats = {
            "requests_validated": 0,
            "requests_rejected": 0,
            "responses_validated": 0,
            "responses_rejected": 0,
            "rate_limited": 0,
            "payload_too_large": 0,
            "malformed_json": 0,
        }
        self._stats_lock = threading.Lock()
    
    def _register_method_schemas(self, custom_schemas: Dict[str, Dict[str, Any]]) -> None:
        """Register method-specific schemas."""
        all_schemas = {**METHOD_SCHEMAS, **custom_schemas}
        
        for method, schemas in all_schemas.items():
            self._method_validators[method] = {}
            if "request" in schemas:
                self._method_validators[method]["request"] = Draft202012Validator(schemas["request"])
            if "response" in schemas:
                self._method_validators[method]["response"] = Draft202012Validator(schemas["response"])
    
    def _check_rate_limit(self, client_id: str, method: Optional[str] = None) -> bool:
        """Check and consume rate limit token (token bucket algorithm)."""
        with self._rate_limit_lock:
            now = time.time()
            state = self._rate_limit_state[client_id]
            
            # Refill tokens
            elapsed = now - state["last_update"]
            refill_rate = self.rate_limit.per_method.get(method, self.rate_limit.requests_per_second)
            state["tokens"] = min(
                self.rate_limit.burst,
                state["tokens"] + elapsed * refill_rate
            )
            state["last_update"] = now
            
            # Consume token
            if state["tokens"] >= 1:
                state["tokens"] -= 1
                return True
            
            # Rate limited
            with self._stats_lock:
                self._stats["rate_limited"] += 1
            return False
    
    def _check_payload_size(self, data: Union[str, bytes, Dict]) -> bool:
        """Check payload size limit."""
        if isinstance(data, str):
            size = len(data.encode("utf-8"))
        elif isinstance(data, bytes):
            size = len(data)
        else:
            size = len(json.dumps(data, separators=(",", ":")).encode("utf-8"))
        
        if size > self.max_payload_size:
            with self._stats_lock:
                self._stats["payload_too_large"] += 1
            return False
        return True
    
    def _check_json_depth(self, obj: Any, depth: int = 0) -> bool:
        """Check JSON nesting depth."""
        if depth > self.max_depth:
            return False
        
        if isinstance(obj, dict):
            return all(self._check_json_depth(v, depth + 1) for v in obj.values())
        elif isinstance(obj, list):
            return all(self._check_json_depth(v, depth + 1) for v in obj)
        return True
    
    def _check_key_count(self, obj: Any) -> bool:
        """Check total key count."""
        count = 0
        
        def count_keys(o: Any) -> int:
            nonlocal count
            if isinstance(o, dict):
                count += len(o)
                for v in o.values():
                    count_keys(v)
            elif isinstance(o, list):
                for v in o:
                    count_keys(v)
        
        count_keys(obj)
        return count <= self.max_keys
    
    def _sanitize_params(self, params: Any) -> Any:
        """Sanitize parameters - remove potentially dangerous content."""
        if params is None:
            return None
        
        if isinstance(params, dict):
            sanitized = {}
            for k, v in params.items():
                # Skip keys that look like internal/prototype pollution
                if k.startswith("__") or k in ("constructor", "prototype", "__proto__"):
                    continue
                sanitized[k] = self._sanitize_params(v)
            return sanitized
        
        elif isinstance(params, list):
            return [self._sanitize_params(v) for v in params]
        
        elif isinstance(params, str):
            # Limit string length
            if len(params) > 10000:
                return params[:10000] + "...[truncated]"
            return params
        
        return params
    
    def _sanitize_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize request object."""
        sanitized = copy.deepcopy(request)
        
        if "params" in sanitized:
            sanitized["params"] = self._sanitize_params(sanitized["params"])
        
        # Ensure id is safe
        if "id" in sanitized and sanitized["id"] is not None:
            if isinstance(sanitized["id"], str) and len(sanitized["id"]) > 64:
                sanitized["id"] = sanitized["id"][:64]
        
        return sanitized
    
    def _sanitize_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize response object."""
        sanitized = copy.deepcopy(response)
        
        if "result" in sanitized:
            sanitized["result"] = self._sanitize_params(sanitized["result"])
        
        if "error" in sanitized and isinstance(sanitized["error"], dict):
            if "data" in sanitized["error"]:
                sanitized["error"]["data"] = self._sanitize_params(sanitized["error"]["data"])
        
        return sanitized
    
    def parse_and_validate(
        self,
        raw_data: Union[str, bytes],
        client_id: str = "default",
    ) -> ValidationResult:
        """
        Parse and validate JSON-RPC request from raw data.
        
        Args:
            raw_data: Raw JSON string or bytes
            client_id: Client identifier for rate limiting
            
        Returns:
            ValidationResult with validation outcome
        """
        # Check payload size
        if not self._check_payload_size(raw_data):
            return ValidationResult(
                valid=False,
                errors=[f"Payload exceeds maximum size of {self.max_payload_size} bytes"]
            )
        
        # Parse JSON
        try:
            if isinstance(raw_data, bytes):
                raw_data = raw_data.decode("utf-8")
            request = json.loads(raw_data)
        except json.JSONDecodeError as e:
            with self._stats_lock:
                self._stats["malformed_json"] += 1
            return ValidationResult(
                valid=False,
                errors=[f"Invalid JSON: {e.msg} at position {e.pos}"]
            )
        
        # Check depth and key count
        if not self._check_json_depth(request):
            return ValidationResult(
                valid=False,
                errors=[f"JSON nesting depth exceeds maximum of {self.max_depth}"]
            )
        
        if not self._check_key_count(request):
            return ValidationResult(
                valid=False,
                errors=[f"Total key count exceeds maximum of {self.max_keys}"]
            )
        
        # Validate based on type (request, notification, or batch)
        if isinstance(request, list):
            # Batch request
            return self._validate_batch(request, client_id)
        elif request.get("id") is not None or "id" in request:
            # Request with id
            return self._validate_request(request, client_id)
        else:
            # Notification (no id)
            return self._validate_notification(request, client_id)
    
    def _validate_request(self, request: Dict[str, Any], client_id: str) -> ValidationResult:
        """Validate a JSON-RPC request."""
        # Rate limit
        method = request.get("method", "")
        if not self._check_rate_limit(client_id, method):
            return ValidationResult(
                valid=False,
                errors=["Rate limit exceeded"]
            )
        
        # Base schema validation
        errors = []
        for error in self._request_validator.iter_errors(request):
            errors.append(f"{'.'.join(str(p) for p in error.path)}: {error.message}")
        
        if errors:
            with self._stats_lock:
                self._stats["requests_rejected"] += 1
            return ValidationResult(valid=False, errors=errors)
        
        # Method-specific validation
        method = request.get("method", "")
        if method in self._method_validators:
            validator = self._method_validators[method].get("request")
            if validator:
                for error in validator.iter_errors(request.get("params", {})):
                    errors.append(f"params.{'.'.join(str(p) for p in error.path)}: {error.message}")
        
        if errors:
            with self._stats_lock:
                self._stats["requests_rejected"] += 1
            return ValidationResult(valid=False, errors=errors)
        
        # Sanitize
        sanitized = self._sanitize_request(request)
        
        with self._stats_lock:
            self._stats["requests_validated"] += 1
        
        return ValidationResult(valid=True, sanitized=sanitized)
    
    def _validate_notification(self, notification: Dict[str, Any], client_id: str) -> ValidationResult:
        """Validate a JSON-RPC notification."""
        # Rate limit
        method = notification.get("method", "")
        if not self._check_rate_limit(client_id, method):
            return ValidationResult(
                valid=False,
                errors=["Rate limit exceeded"]
            )
        
        # Base schema validation
        errors = []
        for error in self._notification_validator.iter_errors(notification):
            errors.append(f"{'.'.join(str(p) for p in error.path)}: {error.message}")
        
        if errors:
            with self._stats_lock:
                self._stats["requests_rejected"] += 1
            return ValidationResult(valid=False, errors=errors)
        
        # Method-specific validation
        method = notification.get("method", "")
        if method in self._method_validators:
            validator = self._method_validators[method].get("request")
            if validator:
                for error in validator.iter_errors(notification.get("params", {})):
                    errors.append(f"params.{'.'.join(str(p) for p in error.path)}: {error.message}")
        
        if errors:
            with self._stats_lock:
                self._stats["requests_rejected"] += 1
            return ValidationResult(valid=False, errors=errors)
        
        sanitized = self._sanitize_request(notification)
        
        with self._stats_lock:
            self._stats["requests_validated"] += 1
        
        return ValidationResult(valid=True, sanitized=sanitized)
    
    def _validate_batch(self, batch: List[Dict[str, Any]], client_id: str) -> ValidationResult:
        """Validate a batch request."""
        if not batch:
            return ValidationResult(valid=False, errors=["Empty batch"])
        
        if len(batch) > 100:
            return ValidationResult(valid=False, errors=["Batch size exceeds maximum of 100"])
        
        results = []
        all_valid = True
        all_errors = []
        
        for item in batch:
            if not isinstance(item, dict):
                all_valid = False
                all_errors.append("Batch item must be an object")
                continue
            
            if "id" in item and item["id"] is not None:
                result = self._validate_request(item, client_id)
            else:
                result = self._validate_notification(item, client_id)
            
            if not result.valid:
                all_valid = False
                all_errors.extend(result.errors)
            results.append(result.sanitized)
        
        if not all_valid:
            with self._stats_lock:
                self._stats["requests_rejected"] += 1
            return ValidationResult(valid=False, errors=all_errors)
        
        with self._stats_lock:
            self._stats["requests_validated"] += 1
        
        return ValidationResult(valid=True, sanitized=results)
    
    def validate_response(self, response: Dict[str, Any]) -> ValidationResult:
        """
        Validate a JSON-RPC response.
        
        Args:
            response: Response object
            
        Returns:
            ValidationResult
        """
        # Check payload size
        if not self._check_payload_size(response):
            return ValidationResult(
                valid=False,
                errors=[f"Payload exceeds maximum size of {self.max_payload_size} bytes"]
            )
        
        # Check depth and key count
        if not self._check_json_depth(response):
            return ValidationResult(
                valid=False,
                errors=[f"JSON nesting depth exceeds maximum of {self.max_depth}"]
            )
        
        if not self._check_key_count(response):
            return ValidationResult(
                valid=False,
                errors=[f"Total key count exceeds maximum of {self.max_keys}"]
            )
        
        # Base schema validation
        errors = []
        for error in self._response_validator.iter_errors(response):
            errors.append(f"{'.'.join(str(p) for p in error.path)}: {error.message}")
        
        # Method-specific validation for successful responses
        if "result" in response:
            # We don't know the method from response alone, but we can check structure
            pass
        
        if errors:
            with self._stats_lock:
                self._stats["responses_rejected"] += 1
            return ValidationResult(valid=False, errors=errors)
        
        sanitized = self._sanitize_response(response)
        
        with self._stats_lock:
            self._stats["responses_validated"] += 1
        
        return ValidationResult(valid=True, sanitized=sanitized)
    
    def validate_method_response(
        self,
        method: str,
        response: Dict[str, Any]
    ) -> ValidationResult:
        """Validate response for a specific method."""
        result = self.validate_response(response)
        if not result.valid:
            return result
        
        # Additional method-specific validation
        if method in self._method_validators:
            validator = self._method_validators[method].get("response")
            if validator and "result" in response:
                errors = []
                for error in validator.iter_errors(response["result"]):
                    errors.append(f"result.{'.'.join(str(p) for p in error.path)}: {error.message}")
                
                if errors:
                    return ValidationResult(valid=False, errors=errors)
        
        return result
    
    def sanitize(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize a request without validation."""
        return self._sanitize_request(request)
    
    def sanitize_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize a response without validation."""
        return self._sanitize_response(response)
    
    def get_stats(self) -> Dict[str, int]:
        """Get validation statistics."""
        with self._stats_lock:
            return copy.deepcopy(self._stats)
    
    def reset_stats(self) -> None:
        """Reset statistics."""
        with self._stats_lock:
            for key in self._stats:
                self._stats[key] = 0
    
    def reset_rate_limit(self, client_id: str) -> None:
        """Reset rate limit for a client."""
        with self._rate_limit_lock:
            if client_id in self._rate_limit_state:
                del self._rate_limit_state[client_id]
    
    def register_method_schema(
        self,
        method: str,
        request_schema: Optional[Dict[str, Any]] = None,
        response_schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register or update method-specific schema."""
        if method not in self._method_validators:
            self._method_validators[method] = {}
        
        if request_schema:
            self._method_validators[method]["request"] = Draft202012Validator(request_schema)
        
        if response_schema:
            self._method_validators[method]["response"] = Draft202012Validator(response_schema)


# Convenience functions
def validate_jsonrpc_request(
    raw_data: Union[str, bytes],
    client_id: str = "default",
    max_payload_size: int = 1024 * 1024,
) -> ValidationResult:
    """Validate a JSON-RPC request (convenience function)."""
    validator = JSONRPCValidator(max_payload_size=max_payload_size)
    return validator.parse_and_validate(raw_data, client_id)


def validate_jsonrpc_response(response: Dict[str, Any]) -> ValidationResult:
    """Validate a JSON-RPC response (convenience function)."""
    validator = JSONRPCValidator()
    return validator.validate_response(response)


def sanitize_jsonrpc_request(request: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize a JSON-RPC request (convenience function)."""
    validator = JSONRPCValidator()
    return validator.sanitize(request)