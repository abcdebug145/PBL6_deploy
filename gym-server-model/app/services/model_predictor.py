from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import InputLayer as KInputLayer
# Use tf.keras for compatibility
keras = tf.keras

# Patched InputLayer để bỏ batch_shape/batch_input_shape và map về input_shape nếu có,
# giúp tránh lỗi TensorShape unknown khi load model.
class PatchedInputLayer(KInputLayer):
    @classmethod
    def from_config(cls, config):
        batch_shape = config.pop('batch_shape', None)
        batch_input_shape = config.pop('batch_input_shape', None)
        # Nếu input_shape chưa có, lấy từ batch_shape / batch_input_shape
        def _extract(shape):
            return shape[1:] if isinstance(shape, (list, tuple)) and len(shape) > 1 else None
        input_shape = config.get('input_shape')
        if input_shape is None:
            input_shape = _extract(batch_shape) or _extract(batch_input_shape)
            if input_shape is not None:
                config['input_shape'] = input_shape
        return super().from_config(config)

logger = logging.getLogger(__name__)


class ModelPredictor:
    """Service để load và predict model."""

    def __init__(self, model_path: str | Path, label_map: dict[int, str] | None = None):
        """
        Initialize ModelPredictor.
        
        Args:
            model_path: Đường dẫn đến file model (.h5 hoặc .keras)
        """
        try:
            self.model_path = Path(model_path) if not isinstance(model_path, Path) else model_path
            logger.info(f"Initializing ModelPredictor with path: {self.model_path} (type: {type(self.model_path)})")
            self.model = None
            self.label_map = label_map or {0: 'correct', 1: 'arm', 2: 'back'}
            self._load_model()
        except Exception as e:
            logger.error(f"Error in ModelPredictor.__init__: {str(e)}", exc_info=True)
            raise

    def _load_model(self) -> None:
        """Load model từ file."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        logger.info(f"Loading model from: {self.model_path}")
        try:
            # Chuẩn bị custom_objects cho các model dùng mixed precision (DTypePolicy) hoặc InputLayer tùy biến
            custom_objects = {
                'InputLayer': PatchedInputLayer,
                'DTypePolicy': keras.mixed_precision.Policy,
            }

            # Thử load model với các cách khác nhau
            load_attempts = [
                # Cách 1: Load bình thường với keras + custom_objects
                lambda: keras.models.load_model(str(self.model_path), compile=False, custom_objects=custom_objects),
                # Cách 2: Load với tf.keras (fallback) + custom_objects
                lambda: tf.keras.models.load_model(str(self.model_path), compile=False, custom_objects=custom_objects),
                # Cách 3: safe_mode=False (cho phép custom_objects khi gặp batch_shape)
                lambda: keras.models.load_model(str(self.model_path), compile=False, custom_objects=custom_objects, safe_mode=False),
                lambda: tf.keras.models.load_model(str(self.model_path), compile=False, custom_objects=custom_objects, safe_mode=False),
            ]
            
            for i, load_func in enumerate(load_attempts, 1):
                try:
                    logger.info(f"Attempt {i}: Loading model...")
                    self.model = load_func()
                    logger.info(f"Model loaded successfully with attempt {i}")
                    break
                except (TypeError, ValueError) as e:
                    error_str = str(e)
                    if 'batch_shape' in error_str or 'Unrecognized keyword' in error_str:
                        if i == len(load_attempts):
                            # Nếu là model squat, thử strip batch_shape khỏi config để không ảnh hưởng model khác
                            if "squat" in self.model_path.name.lower():
                                logger.warning("Squat model dùng batch_shape, thử strip batch_shape khỏi config...")
                                try:
                                    self._load_model_strip_batchshape()
                                    break
                                except Exception as strip_err:
                                    logger.warning(f"Strip batch_shape thất bại: {strip_err}, fallback batch_shape_fix")
                            # Đã thử hết các cách đơn giản, dùng fix chung
                            logger.warning("Applying generic batch_shape workaround...")
                            self._load_model_with_batch_shape_fix()
                            break
                        else:
                            continue
                    else:
                        # Lỗi khác, raise ngay
                        raise
            else:
                # Nếu không có cách nào thành công và không vào fix
                raise ValueError("All load attempts failed")
            
            # Log model info safely
            try:
                input_shape = self.model.input_shape
                if isinstance(input_shape, (list, tuple)) and len(input_shape) > 0:
                    input_shape_str = str(input_shape[0]) if isinstance(input_shape, list) else str(input_shape)
                else:
                    input_shape_str = str(input_shape)
                logger.info(f"Model loaded successfully. Input shape: {input_shape_str}")
            except Exception as shape_error:
                logger.warning(f"Could not get input shape: {str(shape_error)}")
                logger.info("Model loaded successfully (input shape unknown)")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}", exc_info=True)
            raise

    def _load_model_with_batch_shape_fix(self) -> None:
        """Load model với fix cho batch_shape issue - thử nhiều cách."""
        import json
        import h5py
        
        model_path_str = str(self.model_path)
        logger.info(f"Loading model with batch_shape fix from: {model_path_str}")
        
        # Cách 1: Thử load với keras trực tiếp
        try:
            logger.info("Attempting to load with keras.models.load_model...")
            self.model = keras.models.load_model(
                model_path_str,
                compile=False,
                custom_objects={'InputLayer': PatchedInputLayer},
            )
            logger.info("Model loaded successfully with keras")
            return
        except Exception as e1:
            logger.warning(f"keras.models.load_model failed: {str(e1)}")
        
        # Cách 2: Thử load weights trực tiếp (nếu biết architecture)
        # Nhưng không biết architecture nên skip
        
        # Cách 3: Thử dùng tf.compat.v1 để load model cũ
        try:
            logger.info("Attempting to load with tf.compat.v1...")
            import tensorflow.compat.v1 as tf_v1
            tf_v1.disable_eager_execution()
            # Không dùng được vì model là Keras, không phải TF 1.x
            logger.warning("tf.compat.v1 không phù hợp cho Keras model")
        except Exception as e3:
            logger.debug(f"tf.compat.v1 approach not applicable: {str(e3)}")
        
        # Cách 4: Fix config và load từ JSON (cách cũ nhưng cải thiện)
        try:
            with h5py.File(model_path_str, 'r') as f:
                # Lấy model_config từ attrs hoặc dataset
                model_config_raw = f.attrs.get('model_config')
                if model_config_raw is None and 'model_config' in f:
                    model_config_raw = f['model_config'][()]
                if isinstance(model_config_raw, bytes):
                    model_config_str = model_config_raw.decode('utf-8')
                else:
                    model_config_str = model_config_raw or '{}'
                model_config = json.loads(model_config_str)
                
                # Recursive function để fix batch_shape/batch_input_shape và dtype_policy
                def fix_config(obj, depth=0, max_depth=50):
                    if depth > max_depth:
                        return
                    try:
                        if isinstance(obj, dict):
                            # Fix batch_shape / batch_input_shape
                            if 'batch_shape' in obj:
                                batch_shape = obj['batch_shape']
                                if batch_shape and len(batch_shape) > 1:
                                    obj['input_shape'] = batch_shape[1:]
                                obj.pop('batch_shape', None)
                            if 'batch_input_shape' in obj:
                                batch_shape = obj['batch_input_shape']
                                if batch_shape and len(batch_shape) > 1:
                                    obj['input_shape'] = batch_shape[1:]
                                obj.pop('batch_input_shape', None)
                            
                            # Fix dtype_policy - convert DTypePolicy dict to string
                            if 'dtype' in obj and isinstance(obj['dtype'], dict):
                                if obj['dtype'].get('class_name') == 'DTypePolicy':
                                    config = obj['dtype'].get('config', {})
                                    obj['dtype'] = config.get('name', 'float32')
                            # Fix sparse/ragged keys that may be incompatible
                            if 'sparse' in obj and obj.get('sparse') is None:
                                obj['sparse'] = False
                            if 'ragged' in obj and obj.get('ragged') is None:
                                obj['ragged'] = False
                            
                            for key, value in list(obj.items()):
                                fix_config(value, depth + 1, max_depth)
                        elif isinstance(obj, list):
                            for item in obj:
                                fix_config(item, depth + 1, max_depth)
                    except Exception as fix_error:
                        if depth < 3:
                            logger.debug(f"Error fixing config at depth {depth}: {str(fix_error)}")
                
                fix_config(model_config)
                
                try:
                    from tensorflow.keras.models import model_from_json
                    from tensorflow.keras.mixed_precision import Policy
                    
                    model_json = json.dumps(model_config)
                    logger.info("Creating model from fixed JSON config...")
                    custom_objects = {'DTypePolicy': Policy, 'InputLayer': PatchedInputLayer}
                    
                    # Cho phép bỏ qua Unknown layer args bằng custom_objects rỗng
                    try:
                        self.model = model_from_json(model_json, custom_objects=custom_objects)
                    except Exception as e1:
                        logger.warning(f"model_from_json with custom_objects failed: {str(e1)}")
                        try:
                            self.model = model_from_json(model_json, custom_objects=None)
                        except Exception as e2:
                            logger.error(f"model_from_json without custom_objects failed: {str(e2)}", exc_info=True)
                            raise
                    
                    logger.info("Model created from JSON, loading weights...")
                    try:
                        self.model.load_weights(model_path_str)
                    except Exception as werr:
                        logger.warning(f"load_weights strict failed: {werr}, trying by_name/skip_mismatch")
                        self.model.load_weights(model_path_str, by_name=True, skip_mismatch=True)
                    logger.info("Weights loaded successfully")
                    return
                except Exception as json_error:
                    logger.error(f"model_from_json failed: {str(json_error)}", exc_info=True)
                    raise ValueError(
                        f"Cannot load model after config fix: {str(json_error)}. "
                        f"Model may need to be resaved with compatible TensorFlow."
                    )
                
        except Exception as json_error:
            logger.error(f"Error with JSON fix: {str(json_error)}", exc_info=True)
        
        # Nếu tất cả đều fail, thử load với warnings suppressed
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                logger.info("Final attempt: Loading with all warnings suppressed...")
                self.model = keras.models.load_model(
                    model_path_str,
                    compile=False,
                    custom_objects={
                        'InputLayer': PatchedInputLayer,
                        'DTypePolicy': keras.mixed_precision.Policy,
                    },
                )
                logger.info("Model loaded with warnings suppressed")
                return
        except Exception as final_error:
            logger.error(f"All loading methods failed: {str(final_error)}")
            raise ValueError(
                f"Failed to load model. Model may be incompatible with TensorFlow 2.10. "
                f"Error: {str(final_error)}. "
                f"Consider: 1) Retraining model with TF 2.10+, 2) Using TF 2.9/2.8 to load and resave, "
                f"3) Converting model to SavedModel format."
            )

    def _load_model_strip_batchshape(self) -> None:
        """
        Chỉ dùng cho squat: strip batch_shape/batch_input_shape khỏi model_config trước khi load.
        Không đụng tới các model khác.
        """
        import h5py
        import json

        with h5py.File(str(self.model_path), "r") as f:
            model_config_raw = f.attrs.get("model_config")
            if model_config_raw is None and "model_config" in f:
                model_config_raw = f["model_config"][()]
            if isinstance(model_config_raw, bytes):
                model_config_str = model_config_raw.decode("utf-8")
            else:
                model_config_str = model_config_raw or "{}"
            model_config = json.loads(model_config_str)

        def strip_bs(obj, depth=0, max_depth=50):
            if depth > max_depth:
                return
            if isinstance(obj, dict):
                if "batch_shape" in obj:
                    bs = obj.pop("batch_shape")
                    if bs and len(bs) > 1 and "input_shape" not in obj:
                        obj["input_shape"] = bs[1:]
                if "batch_input_shape" in obj:
                    bs = obj.pop("batch_input_shape")
                    if bs and len(bs) > 1 and "input_shape" not in obj:
                        obj["input_shape"] = bs[1:]
                for v in obj.values():
                    strip_bs(v, depth + 1, max_depth)
            elif isinstance(obj, list):
                for v in obj:
                    strip_bs(v, depth + 1, max_depth)

        strip_bs(model_config)

        from tensorflow.keras.models import model_from_json

        custom_objects = {
            "InputLayer": PatchedInputLayer,
            "DTypePolicy": keras.mixed_precision.Policy,
        }
        model_json = json.dumps(model_config)
        self.model = model_from_json(model_json, custom_objects=custom_objects)
        self.model.load_weights(str(self.model_path))

    def predict_with_confidence(self, X: np.ndarray) -> list[dict[str, Any]]:
        """
        Predict với thông tin chi tiết (label, confidence, probabilities).
        
        Args:
            X: Array các rep đã padding
        
        Returns:
            List dictionaries chứa:
            - rep_id: ID của rep
            - label: Label dự đoán (C, A, B, etc.)
            - confidence: Độ tin cậy (0-1)
            - probabilities: Dict probabilities cho từng class
        """
        if self.model is None:
            raise ValueError("Model not loaded")

        if len(X) == 0:
            return []

        predictions = self.model.predict(X, verbose=0)

        results = []
        label_map = self.label_map or {0: 'correct', 1: 'arm', 2: 'back'}

        # Handle different prediction shapes
        if len(predictions.shape) == 1:
            # 1D array: [class_idx, class_idx, ...]
            predictions = predictions.reshape(-1, 1)

        for i, pred in enumerate(predictions):
            # Flatten if needed
            pred_flat = pred.flatten() if hasattr(pred, 'flatten') else np.array([pred])
            
            if len(pred_flat) == 1:
                # Single value output (class index)
                class_idx = int(pred_flat[0])
                confidence = 1.0
                probabilities = {label_map.get(class_idx, f'Class_{class_idx}'): 1.0}
            else:
                # Multi-class output (probabilities)
                class_idx = int(np.argmax(pred_flat))
                confidence = float(np.max(pred_flat))
                probabilities = {
                    label_map.get(j, f'Class_{j}'): float(prob)
                    for j, prob in enumerate(pred_flat)
                }

            results.append({
                'rep_id': i,
                'label': label_map.get(class_idx, f'Class_{class_idx}'),
                'confidence': confidence,
                'probabilities': probabilities,
            })

        logger.info(f"Predictions completed: {len(results)} rep(s) predicted")
        return results


