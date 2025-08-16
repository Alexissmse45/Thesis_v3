from django.db import models

# IMPORTANT:
# These models reflect existing tables in PostgreSQL.
# managed=False prevents Django from trying to create/alter them.
# Make sure your DB 'search_path' includes 'public' so db_table works.

class Users(models.Model):
    user_id = models.CharField(primary_key=True, max_length=255)
    full_name = models.CharField(max_length=100)
    email = models.CharField(unique=True, max_length=100)
    password = models.CharField(max_length=255)

    class Meta:
        
        db_table = "users"

    def __str__(self):
        return f"{self.full_name} <{self.email}>"

class UserInput(models.Model):
    input_id = models.CharField(primary_key=True, max_length=255)
    user = models.ForeignKey(Users, models.DO_NOTHING, db_column="user_id", to_field="user_id", null=True, blank=True)
    input_text = models.TextField(blank=True, null=True)
    input_image_path = models.CharField(max_length=255, blank=True, null=True)

    class Meta:
        
        db_table = "user_input"

    def __str__(self):
        return self.input_id

class InjuryCategories(models.Model):
    injury_id = models.CharField(primary_key=True, max_length=255)
    injury_name = models.CharField(unique=True, max_length=100, blank=True, null=True)
    description = models.TextField(blank=True, null=True)

    class Meta:
        
        db_table = "injury_categories"

    def __str__(self):
        return self.injury_name or self.injury_id

class Predictions(models.Model):
    prediction_id = models.CharField(primary_key=True, max_length=255)
    input = models.ForeignKey(UserInput, models.DO_NOTHING, db_column="input_id", to_field="input_id", blank=True, null=True)
    injury = models.ForeignKey(InjuryCategories, models.DO_NOTHING, db_column="injury_id", to_field="injury_id", blank=True, null=True)
    confidence_score = models.FloatField(blank=True, null=True)
    prediction_time = models.DateTimeField(blank=True, null=True)

    class Meta:
        
        db_table = "predictions"

    def __str__(self):
        return f"{self.prediction_id}"

class FirstAidAdvice(models.Model):
    SEVERITY_CHOICES = (
        ("low", "low"),
        ("moderate", "moderate"),
        ("high", "high"),
    )
    advice_id = models.CharField(primary_key=True, max_length=255)
    prediction = models.ForeignKey(Predictions, models.DO_NOTHING, db_column="prediction_id", to_field="prediction_id", blank=True, null=True)
    advice_text = models.TextField()
    severity_level = models.CharField(max_length=9, choices=SEVERITY_CHOICES, blank=True, null=True)
    confidence_score = models.FloatField(blank=True, null=True)
    is_confidence_low = models.BooleanField(default=False)

    class Meta:
        
        db_table = "first_aid_advice"

    def __str__(self):
        return self.advice_id
