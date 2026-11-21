"""Authentication routes (Registration, Login, User Profile)."""

from datetime import datetime, timezone
import uuid
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import _get_db_connection, _hash_password, get_current_user_id, init_api_databases
from app.api.schemas import AuthResponse, LoginRequest, RegisterRequest, UserProfile
from app.core.logging import logger

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(request: RegisterRequest) -> AuthResponse:
    """Register a new user account."""
    init_api_databases()
    conn = _get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT user_id FROM users WHERE username = ? OR email = ?", (request.username, request.email))
    existing = cursor.fetchone()
    if existing:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username or email is already registered."
        )

    user_id = f"user_{uuid.uuid4().hex[:12]}"
    pw_hash = _hash_password(request.password)
    token = f"tok_{uuid.uuid4().hex}"
    now_iso = datetime.now(timezone.utc).isoformat()

    cursor.execute(
        """
        INSERT INTO users (user_id, username, email, password_hash, full_name, token, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (user_id, request.username, request.email, pw_hash, request.full_name, token, now_iso)
    )
    conn.commit()
    conn.close()

    logger.info(f"Registered new user '{request.username}' (ID: {user_id})")
    return AuthResponse(
        access_token=token,
        token_type="bearer",
        user_id=user_id,
        username=request.username,
        email=request.email,
        message="Registration successful"
    )


@router.post("/login", response_model=AuthResponse)
async def login(request: LoginRequest) -> AuthResponse:
    """Authenticate an existing user and obtain bearer access token."""
    init_api_databases()
    conn = _get_db_connection()
    cursor = conn.cursor()

    pw_hash = _hash_password(request.password)
    cursor.execute(
        "SELECT * FROM users WHERE (username = ? OR email = ?) AND password_hash = ?",
        (request.username, request.username, pw_hash)
    )
    user = cursor.fetchone()

    if not user:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password."
        )

    # Refresh or generate new token
    new_token = f"tok_{uuid.uuid4().hex}"
    cursor.execute("UPDATE users SET token = ? WHERE user_id = ?", (new_token, user["user_id"]))
    conn.commit()
    conn.close()

    logger.info(f"User '{user['username']}' logged in successfully.")
    return AuthResponse(
        access_token=new_token,
        token_type="bearer",
        user_id=user["user_id"],
        username=user["username"],
        email=user["email"],
        message="Login successful"
    )


@router.get("/profile", response_model=UserProfile)
async def get_profile(current_user_id: str = Depends(get_current_user_id)) -> UserProfile:
    """Get active user profile."""
    init_api_databases()
    conn = _get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE user_id = ?", (current_user_id,))
    user = cursor.fetchone()
    conn.close()

    if not user:
        # Return synthetic profile for default_user or external caller
        return UserProfile(
            user_id=current_user_id,
            username=current_user_id,
            email=f"{current_user_id}@research-assistant.local",
            full_name=current_user_id.replace("_", " ").title(),
            created_at=datetime.now(timezone.utc).isoformat()
        )

    return UserProfile(
        user_id=user["user_id"],
        username=user["username"],
        email=user["email"],
        full_name=user["full_name"],
        created_at=user["created_at"]
    )

