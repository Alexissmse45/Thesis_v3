from rest_framework import serializers
from .models import Users, UserInput, InjuryCategories, Predictions, FirstAidAdvice

class UsersSerializer(serializers.ModelSerializer):
    class Meta:
        model = Users
        fields = "__all__"

class UserInputSerializer(serializers.ModelSerializer):
    class Meta:
        model = UserInput
        fields = "__all__"

class InjuryCategoriesSerializer(serializers.ModelSerializer):
    class Meta:
        model = InjuryCategories
        fields = "__all__"

class PredictionsSerializer(serializers.ModelSerializer):
    class Meta:
        model = Predictions
        fields = "__all__"

class FirstAidAdviceSerializer(serializers.ModelSerializer):
    class Meta:
        model = FirstAidAdvice
        fields = "__all__"
