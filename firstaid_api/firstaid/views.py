import os
import uuid
from typing import Optional, Dict, Any

from django.db import transaction
from django.conf import settings
from django.utils import timezone

from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework.parsers import JSONParser, MultiPartParser, FormParser

from .models import Users, UserInput, InjuryCategories, Predictions, FirstAidAdvice
from .serializers import (
    UsersSerializer, UserInputSerializer, InjuryCategoriesSerializer,
    PredictionsSerializer, FirstAidAdviceSerializer
)
from .services.rbs import rbs_infer, SEEK_PROFESSIONAL
from .services.inference import (
    TORCH_OK, get_class_index_map, load_model, preprocess_image, predict_logits, to_probs, fuse_probs
)

# ------------------ CRUD / READ-ONLY API ------------------

class UsersViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Users.objects.all()
    serializer_class = UsersSerializer

class UserInputViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = UserInput.objects.all()
    serializer_class = UserInputSerializer

class InjuryCategoriesViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = InjuryCategories.objects.all()
    serializer_class = InjuryCategoriesSerializer

class PredictionsViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Predictions.objects.all()
    serializer_class = PredictionsSerializer

class FirstAidAdviceViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = FirstAidAdvice.objects.all()
    serializer_class = FirstAidAdviceSerializer

# ------------------ PREDICT ENDPOINT ------------------

class PredictAPIView(APIView):
    parser_classes = (JSONParser, MultiPartParser, FormParser)

    def post(self, request, *args, **kwargs):
        user_id = request.data.get("user_id")
        input_text = request.data.get("text") or request.data.get("input_text")
        image_file = request.FILES.get("image") or request.FILES.get("file")

        # Get classes from DB
        injury_ids, class_names = get_class_index_map()
        num_classes = len(class_names)

        image_probs = None
        image_label_idx = None
        image_label_name = None
        image_conf = None
        model_msg = None

        # ----- IMAGE (CNN) PATH -----
        if image_file is not None:
            # save uploaded image to MEDIA for traceability
            os.makedirs(os.path.join(settings.MEDIA_ROOT, "uploads"), exist_ok=True)
            save_name = f"{uuid.uuid4().hex}_{image_file.name}"
            save_path = os.path.join(settings.MEDIA_ROOT, "uploads", save_name)
            with open(save_path, "wb+") as dest:
                for chunk in image_file.chunks():
                    dest.write(chunk)

            tensor = preprocess_image(save_path) if TORCH_OK else None
            model, model_err = load_model(num_classes=num_classes)
            if model_err:
                model_msg = model_err
            if model is not None and tensor is not None:
                logits = predict_logits(model, tensor)
                probs = to_probs(logits)
                image_probs = probs.tolist()
                image_label_idx = int(probs.argmax().item())
                image_label_name = class_names[image_label_idx]
                image_conf = float(probs.max().item())
            else:
                # If model missing or torch not installed, mark as low confidence
                image_label_idx = None
                image_label_name = None
                image_conf = 0.0

        # ----- TEXT (RBS) PATH -----
        text_probs = None
        text_label_idx = None
        text_label_name = None
        text_conf = None
        text_severity = None
        text_advice = None
        is_low_text = False

        rbs_out = rbs_infer(input_text) if input_text else None
        if rbs_out:
            text_label_name = rbs_out["label"]
            text_conf = float(rbs_out["confidence"])
            text_severity = rbs_out["severity"]
            text_advice = rbs_out["advice_text"]
            is_low_text = rbs_out.get("is_low", False)
            # Build a pseudo-prob vector for fusion
            #  - place text confidence at the matching class index if exists
            #  - distribute small mass to others
            text_probs = [0.0] * max(1, num_classes)
            if text_label_name in class_names:
                idx = class_names.index(text_label_name)
                text_label_idx = idx
                base = (1.0 - text_conf) / (num_classes - 1) if num_classes > 1 else 0.0
                for i in range(num_classes):
                    text_probs[i] = base
                text_probs[idx] = text_conf
            else:
                # unknown class
                text_probs = None

        # ----- FUSION ----- (SOP 3)
        fused_probs = None
        if image_probs is not None or text_probs is not None:
            fused = fuse_probs(image_probs, text_probs, alpha=0.6)
            if fused is not None:
                import torch
                fused_probs = fused.tolist()
                top_idx = int(torch.tensor(fused_probs).argmax().item())
                top_conf = float(torch.tensor(fused_probs).max().item())
                final_label_idx = top_idx
                final_label_name = class_names[top_idx] if top_idx < len(class_names) else None
                final_conf = top_conf
            else:
                final_label_idx = None
                final_label_name = None
                final_conf = 0.0
        else:
            final_label_idx = None
            final_label_name = None
            final_conf = 0.0

        # Prefer single-source outputs if only one was provided
        if image_file is not None and input_text is None and image_label_name is not None:
            final_label_idx = image_label_idx
            final_label_name = image_label_name
            final_conf = image_conf
        if input_text is not None and image_file is None and text_label_name is not None:
            final_label_idx = text_label_idx
            final_label_name = text_label_name
            final_conf = text_conf

        # Advice selection
        # If RBS produced advice for this label, use it. Else generic.
        GENERIC_ADVICE = "Keep the person safe and comfortable. If symptoms worsen, seek professional medical help."
        advice_text = text_advice if (text_advice and text_label_name == final_label_name) else GENERIC_ADVICE
        severity_level = text_severity if text_severity else "moderate"

        # Confidence thresholding (SOP 4)
        THRESHOLD = 0.6
        is_confidence_low = final_conf < THRESHOLD
        if is_confidence_low:
            advice_text = SEEK_PROFESSIONAL

        # Persist to DB (UserInput, Predictions, FirstAidAdvice)
        with transaction.atomic():
            input_id = uuid.uuid4().hex
            ui = UserInput(
                input_id=input_id,
                user_id=user_id if user_id else None,
                input_text=input_text,
                input_image_path=os.path.join("uploads", save_name) if image_file is not None else None,
            )
            ui.save(force_insert=True)

            prediction_id = uuid.uuid4().hex
            injury_fk = None
            if final_label_name in class_names:
                injury_fk = InjuryCategories.objects.filter(injury_id__in=[]).first()  # placeholder default None
                # find injury_id by name
                idx = class_names.index(final_label_name)
                injury_id = injury_ids[idx] if idx < len(injury_ids) else None
            else:
                injury_id = None

            pred = Predictions(
                prediction_id=prediction_id,
                input_id=input_id,
                injury_id=injury_id,
                confidence_score=final_conf,
                prediction_time=timezone.now(),
            )
            pred.save(force_insert=True)

            advice = FirstAidAdvice(
                advice_id=uuid.uuid4().hex,
                prediction_id=prediction_id,
                advice_text=advice_text,
                severity_level=severity_level if severity_level in ["low","moderate","high"] else "moderate",
                confidence_score=final_conf,
                is_confidence_low=is_confidence_low,
            )
            advice.save(force_insert=True)

        resp = {
            "prediction_id": prediction_id,
            "injury_id": injury_id,
            "injury_name": final_label_name,
            "confidence": round(final_conf, 4),
            "is_confidence_low": is_confidence_low,
            "advice_text": advice_text,
            "severity_level": severity_level,
        }
        if model_msg:
            resp["note"] = model_msg

        return Response(resp, status=status.HTTP_200_OK)
