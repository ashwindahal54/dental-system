from fastapi import APIRouter, Depends

from app.models.user import User
from app.schemas.user import UserProfile
from app.services.auth_service import get_current_user

router = APIRouter(prefix="/api/users", tags=["users"])


@router.get("/me", response_model=UserProfile)
def get_profile(current_user: User = Depends(get_current_user)) -> User:
    return current_user
