package org.sleepwatcher;

import android.content.Context;
import android.graphics.ImageFormat;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Size;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Camera2 -> NV21 bridge for python-for-android.
 *
 * The p4a OpenCV build disables Java bindings, so cv2.VideoCapture has no
 * Android camera backend. Kivy's camera providers are not usable from a plain
 * Python worker thread either. Keep every Camera2 callback on a Java
 * HandlerThread and let Python pull the newest frame with read(), exactly like
 * AudioBridge does for AudioRecord: pyjnius converts a returned byte[] into a
 * native ByteArray and never has to marshal a Java interface implementation.
 */
public final class CameraBridge {

    private static final Object LOCK = new Object();
    private static CameraDevice camera;
    private static CameraCaptureSession session;
    private static ImageReader reader;
    private static HandlerThread thread;
    private static Handler handler;
    private static byte[] latest;
    private static int frameWidth;
    private static int frameHeight;
    private static int rotation;
    private static volatile String lastError = "";
    private static final AtomicLong FRAMES = new AtomicLong();

    private CameraBridge() {
    }

    /** Opens the back camera and starts a repeating preview request. */
    public static String start(Context ctx, int reqWidth, int reqHeight) {
        synchronized (LOCK) {
            stop();
            lastError = "";
            if (ctx == null) {
                lastError = "CameraBridge: Context is null";
                return lastError;
            }
            try {
                CameraManager manager = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
                if (manager == null) {
                    lastError = "CameraBridge: CameraManager unavailable";
                    return lastError;
                }
                String[] ids = manager.getCameraIdList();
                String chosen = null;
                for (String id : ids) {
                    CameraCharacteristics cc = manager.getCameraCharacteristics(id);
                    Integer facing = cc.get(CameraCharacteristics.LENS_FACING);
                    if (facing != null && facing.intValue() == CameraCharacteristics.LENS_FACING_BACK) {
                        chosen = id;
                        break;
                    }
                }
                if (chosen == null && ids.length > 0) {
                    chosen = ids[0];
                }
                if (chosen == null) {
                    lastError = "CameraBridge: device has no camera";
                    return lastError;
                }
                CameraCharacteristics cc = manager.getCameraCharacteristics(chosen);
                rotation = computeRotation(ctx, cc);
                StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                Size[] sizes = map == null ? null : map.getOutputSizes(ImageFormat.YUV_420_888);
                Size best = pickSize(sizes, reqWidth, reqHeight);
                if (best == null) {
                    lastError = "CameraBridge: no YUV_420_888 output size";
                    return lastError;
                }
                frameWidth = best.getWidth();
                frameHeight = best.getHeight();

                thread = new HandlerThread("sw-camera2");
                thread.start();
                handler = new Handler(thread.getLooper());
                reader = ImageReader.newInstance(frameWidth, frameHeight, ImageFormat.YUV_420_888, 3);
                reader.setOnImageAvailableListener(new ImageReader.OnImageAvailableListener() {
                    @Override
                    public void onImageAvailable(ImageReader r) {
                        onFrame(r);
                    }
                }, handler);

                final Surface surface = reader.getSurface();
                manager.openCamera(chosen, new CameraDevice.StateCallback() {
                    @Override
                    public void onOpened(CameraDevice dev) {
                        synchronized (LOCK) {
                            camera = dev;
                        }
                        try {
                            List<Surface> targets = new ArrayList<Surface>();
                            targets.add(surface);
                            dev.createCaptureSession(targets, new CameraCaptureSession.StateCallback() {
                                @Override
                                public void onConfigured(CameraCaptureSession s) {
                                    synchronized (LOCK) {
                                        session = s;
                                    }
                                    try {
                                        CaptureRequest.Builder builder =
                                                dev.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                                        builder.addTarget(surface);
                                        builder.set(CaptureRequest.CONTROL_AF_MODE,
                                                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                                        s.setRepeatingRequest(builder.build(), null, handler);
                                    } catch (Exception exc) {
                                        lastError = "CameraBridge request: " + exc;
                                    }
                                }

                                @Override
                                public void onConfigureFailed(CameraCaptureSession s) {
                                    lastError = "CameraBridge: capture session configure failed";
                                }
                            }, handler);
                        } catch (Exception exc) {
                            lastError = "CameraBridge session: " + exc;
                        }
                    }

                    @Override
                    public void onDisconnected(CameraDevice dev) {
                        lastError = "CameraBridge: camera disconnected";
                        dev.close();
                    }

                    @Override
                    public void onError(CameraDevice dev, int error) {
                        lastError = "CameraBridge: camera error " + error;
                    }
                }, handler);
                return "";
            } catch (CameraAccessException exc) {
                lastError = "CameraBridge access: " + exc.getMessage();
            } catch (SecurityException exc) {
                lastError = "CameraBridge: CAMERA permission denied";
            } catch (Exception exc) {
                lastError = "CameraBridge start: " + exc;
            }
            return lastError;
        }
    }

    /**
     * Degrees the raw sensor frame must be rotated clockwise to appear upright.
     * Back-facing sensors are commonly mounted at 90 degrees, so a portrait
     * screen needs a 90-degree clockwise rotation of the delivered frames.
     */
    private static int computeRotation(Context ctx, CameraCharacteristics cc) {
        Integer sensor = cc.get(CameraCharacteristics.SENSOR_ORIENTATION);
        int sensorDeg = sensor == null ? 90 : sensor.intValue();
        int deviceDeg = 0;
        try {
            android.view.WindowManager wm =
                    (android.view.WindowManager) ctx.getSystemService(Context.WINDOW_SERVICE);
            if (wm != null) {
                int r = wm.getDefaultDisplay().getRotation();
                if (r == Surface.ROTATION_90) deviceDeg = 90;
                else if (r == Surface.ROTATION_180) deviceDeg = 180;
                else if (r == Surface.ROTATION_270) deviceDeg = 270;
            }
        } catch (Exception ignored) {
        }
        return (sensorDeg - deviceDeg + 360) % 360;
    }

    /** 0 / 90 / 180 / 270 - clockwise rotation needed for an upright preview. */
    public static int rotation() {
        return rotation;
    }

    private static Size pickSize(Size[] sizes, int reqWidth, int reqHeight) {
        if (sizes == null || sizes.length == 0) {
            return null;
        }
        long target = (long) reqWidth * reqHeight;
        Size best = null;
        long bestScore = Long.MAX_VALUE;
        for (Size s : sizes) {
            long area = (long) s.getWidth() * s.getHeight();
            // Keep Python-side per-frame work bounded; prefer the closest size
            // to the requested one, penalising anything much larger.
            long score = Math.abs(area - target);
            if (area > target * 2) {
                score += (area - target * 2) * 4;
            }
            if (score < bestScore) {
                bestScore = score;
                best = s;
            }
        }
        return best;
    }

    private static void onFrame(ImageReader r) {
        Image image = null;
        try {
            image = r.acquireLatestImage();
            if (image == null || image.getPlanes().length < 3) {
                return;
            }
            byte[] nv21 = toNv21(image.getPlanes(), image.getWidth(), image.getHeight());
            if (nv21 != null) {
                synchronized (LOCK) {
                    latest = nv21;
                }
                FRAMES.incrementAndGet();
            }
        } catch (Exception exc) {
            lastError = "CameraBridge frame: " + exc;
        } finally {
            if (image != null) {
                image.close();
            }
        }
    }

    /** YUV_420_888 -> NV21 (Y plane then interleaved VU), tightly packed. */
    private static byte[] toNv21(Image.Plane[] planes, int w, int h) {
        ByteBuffer yb = planes[0].getBuffer();
        ByteBuffer ub = planes[1].getBuffer();
        ByteBuffer vb = planes[2].getBuffer();
        int yRow = planes[0].getRowStride(), yPix = planes[0].getPixelStride();
        int uRow = planes[1].getRowStride(), uPix = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride(), vPix = planes[2].getPixelStride();
        int ySize = w * h;
        byte[] out = new byte[ySize + ySize / 2];

        for (int row = 0; row < h; row++) {
            int src = row * yRow;
            int dst = row * w;
            for (int col = 0; col < w; col++) {
                out[dst + col] = yb.get(src + col * yPix);
            }
        }
        int idx = ySize;
        int halfW = w / 2, halfH = h / 2;
        for (int row = 0; row < halfH; row++) {
            for (int col = 0; col < halfW; col++) {
                out[idx++] = vb.get(row * vRow + col * vPix);
                out[idx++] = ub.get(row * uRow + col * uPix);
            }
        }
        return out;
    }

    /** Consumes the newest NV21 frame, or null when no new frame arrived. */
    public static byte[] read() {
        synchronized (LOCK) {
            byte[] out = latest;
            latest = null;
            return out;
        }
    }

    public static int width() {
        return frameWidth;
    }

    public static int height() {
        return frameHeight;
    }

    public static long frameCount() {
        return FRAMES.get();
    }

    public static String error() {
        return lastError;
    }

    public static void stop() {
        synchronized (LOCK) {
            try {
                if (session != null) {
                    session.close();
                }
            } catch (Exception ignored) {
            }
            session = null;
            try {
                if (camera != null) {
                    camera.close();
                }
            } catch (Exception ignored) {
            }
            camera = null;
            try {
                if (reader != null) {
                    reader.close();
                }
            } catch (Exception ignored) {
            }
            reader = null;
            try {
                if (thread != null) {
                    thread.quitSafely();
                }
            } catch (Exception ignored) {
            }
            thread = null;
            handler = null;
            latest = null;
            frameWidth = 0;
            frameHeight = 0;
            rotation = 0;
            FRAMES.set(0);
        }
    }
}
