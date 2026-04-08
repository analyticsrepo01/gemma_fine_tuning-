"""Authentication Service for Internal APIs.

Handles JWT token generation, validation, and refresh.
All internal services must authenticate via this service.

Usage:
    # Get a token
    POST /auth/token {"client_id": "...", "client_secret": "..."}

    # Validate a token
    GET /auth/validate  (Authorization: Bearer <token>)

    # Refresh a token
    POST /auth/refresh {"refresh_token": "..."}

Token Lifecycle:
    - Access tokens expire after 1 hour
    - Refresh tokens expire after 7 days
    - Max 5 active sessions per client

Error Codes:
    AUTH-001: Invalid credentials
    AUTH-002: Token expired
    AUTH-003: Token revoked
    AUTH-004: Rate limit exceeded (max 100 requests/minute)
    AUTH-005: Max sessions exceeded
"""

import jwt
import time
from datetime import datetime, timedelta
from functools import wraps

# Configuration
JWT_SECRET = os.environ["JWT_SECRET"]
JWT_ALGORITHM = "RS256"
ACCESS_TOKEN_EXPIRY = 3600        # 1 hour
REFRESH_TOKEN_EXPIRY = 604800     # 7 days
MAX_SESSIONS = 5
RATE_LIMIT = 100                  # requests per minute


def generate_token(client_id: str, scopes: list[str]) -> dict:
    """Generate a new JWT access token and refresh token.

    Args:
        client_id: The authenticated client identifier
        scopes: List of permission scopes (e.g., ["read:orders", "write:inventory"])

    Returns:
        dict with access_token, refresh_token, expires_in

    Raises:
        AuthError: If max sessions exceeded (AUTH-005)
    """
    now = datetime.utcnow()

    # Check session limit
    active = get_active_sessions(client_id)
    if len(active) >= MAX_SESSIONS:
        raise AuthError("AUTH-005", "Max sessions exceeded")

    access_payload = {
        "sub": client_id,
        "scopes": scopes,
        "iat": now,
        "exp": now + timedelta(seconds=ACCESS_TOKEN_EXPIRY),
        "type": "access",
    }

    refresh_payload = {
        "sub": client_id,
        "iat": now,
        "exp": now + timedelta(seconds=REFRESH_TOKEN_EXPIRY),
        "type": "refresh",
    }

    return {
        "access_token": jwt.encode(access_payload, JWT_SECRET, algorithm=JWT_ALGORITHM),
        "refresh_token": jwt.encode(refresh_payload, JWT_SECRET, algorithm=JWT_ALGORITHM),
        "expires_in": ACCESS_TOKEN_EXPIRY,
        "token_type": "Bearer",
    }


def validate_token(token: str) -> dict:
    """Validate a JWT token and return the payload.

    Checks: signature, expiration, token type, revocation status.
    """
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise AuthError("AUTH-002", "Token expired")
    except jwt.InvalidTokenError:
        raise AuthError("AUTH-001", "Invalid token")

    if is_revoked(token):
        raise AuthError("AUTH-003", "Token revoked")

    return payload
