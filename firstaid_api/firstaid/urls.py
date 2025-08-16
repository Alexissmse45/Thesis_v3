from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import (
    UsersViewSet, UserInputViewSet, InjuryCategoriesViewSet,
    PredictionsViewSet, FirstAidAdviceViewSet, PredictAPIView
)

router = DefaultRouter()
router.register('users', UsersViewSet, basename='users')
router.register('user-inputs', UserInputViewSet, basename='user-inputs')
router.register('injuries', InjuryCategoriesViewSet, basename='injuries')
router.register('predictions', PredictionsViewSet, basename='predictions')
router.register('advice', FirstAidAdviceViewSet, basename='advice')

urlpatterns = [
    path('', include(router.urls)),
    path('predict/', PredictAPIView.as_view(), name='predict'),
]
