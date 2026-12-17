"""Android 前台服务、运行时权限、WakeLock 与系统设置跳转。

本文件有两个角色：
1. 被 main.py 导入：提供权限申请、启停前台服务、通知更新、电池优化引导等工具；
2. 被 python-for-android 作为 Service 入口执行（buildozer.spec 的 services=...），
   在独立进程中调用 startForeground 常驻通知并保持存活。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

SERVICE_NAME = "monitor"
NOTIFICATION_ID = 1001
CHANNEL_ID = "sleepwatcher_monitor"
STOP_FLAG_NAME = "sleepwatcher_service_stop"

_wake_lock = None
_pending_permission_callbacks: list = []
_pkg_cache = None


def _package_name() -> str:
    """p4a 生成的服务类位于运行时包名下；写死包名会导致 autoclass 找不到类。"""
    global _pkg_cache
    if _pkg_cache:
        return _pkg_cache
    try:
        from android import mActivity  # type: ignore

        name = str(mActivity.getPackageName())
        if name:
            _pkg_cache = name
            return name
    except Exception:
        pass
    _pkg_cache = "org.sleepwatcher"
    return _pkg_cache


def _service_class() -> str:
    return f"{_package_name()}.Service{SERVICE_NAME.capitalize()}"


def _is_android() -> bool:
    return bool(os.environ.get("ANDROID_ARGUMENT") or os.environ.get("ANDROID_PRIVATE"))


def _activity():
    from android import mActivity  # type: ignore

    return mActivity


def _permission_constants():
    try:
        from android.permissions import Permission  # type: ignore
    except Exception:
        Permission = None

    def pick(name: str, fallback: str) -> str:
        return getattr(Permission, name, fallback) if Permission is not None else fallback

    return {
        "RECORD_AUDIO": pick("RECORD_AUDIO", "android.permission.RECORD_AUDIO"),
        "CAMERA": pick("CAMERA", "android.permission.CAMERA"),
        "POST_NOTIFICATIONS": pick("POST_NOTIFICATIONS", "android.permission.POST_NOTIFICATIONS"),
        "READ_MEDIA_AUDIO": pick("READ_MEDIA_AUDIO", "android.permission.READ_MEDIA_AUDIO"),
        "READ_MEDIA_VIDEO": pick("READ_MEDIA_VIDEO", "android.permission.READ_MEDIA_VIDEO"),
        "READ_MEDIA_IMAGES": pick("READ_MEDIA_IMAGES", "android.permission.READ_MEDIA_IMAGES"),
        "READ_EXTERNAL_STORAGE": pick("READ_EXTERNAL_STORAGE", "android.permission.READ_EXTERNAL_STORAGE"),
        "WRITE_EXTERNAL_STORAGE": pick("WRITE_EXTERNAL_STORAGE", "android.permission.WRITE_EXTERNAL_STORAGE"),
        "REQUEST_IGNORE_BATTERY_OPTIMIZATIONS": pick(
            "REQUEST_IGNORE_BATTERY_OPTIMIZATIONS", "android.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS"
        ),
    }


def _sdk_int() -> int:
    try:
        from jnius import autoclass  # type: ignore

        return int(autoclass("android.os.Build$VERSION").SDK_INT)
    except Exception:
        return 0


def required_permissions() -> list[str]:
    """按 Android 版本返回需要动态申请的权限。"""
    perms = _permission_constants()
    required = [perms["RECORD_AUDIO"], perms["CAMERA"]]
    sdk = _sdk_int()
    if sdk >= 33:
        required += [
            perms["POST_NOTIFICATIONS"], perms["READ_MEDIA_AUDIO"],
            perms["READ_MEDIA_VIDEO"], perms["READ_MEDIA_IMAGES"],
        ]
    else:
        required.append(perms["READ_EXTERNAL_STORAGE"])
        if sdk < 29:
            required.append(perms["WRITE_EXTERNAL_STORAGE"])
    return required


def core_permissions(config: Optional[dict] = None) -> list[str]:
    """核心权限按实际启用的采集源裁剪：只开视频时不索要麦克风权限。"""
    perms = _permission_constants()
    cfg = config or {}
    out = []
    if cfg.get("enable_audio", True):
        out.append(perms["RECORD_AUDIO"])
    if cfg.get("enable_video", True):
        out.append(perms["CAMERA"])
    return out or [perms["RECORD_AUDIO"]]


def request_runtime_permissions(callback: Callable[[bool, list[str]], None],
                               config: Optional[dict] = None) -> None:
    """分组串行申请权限：先核心（录音/相机），再可选（通知/媒体）。

    一次性弹 6+ 个权限框会让部分 ROM 在授权回调期间重启/杀掉 Activity；
    分组后每次只有一个系统对话框，且可选权限被拒不影响启动。
    回调参数：(core_ok, denied_permissions)；PC 平台直接返回成功。
    """
    if not _is_android():
        callback(True, [])
        return
    try:
        from android.permissions import check_permission, request_permissions  # type: ignore
    except Exception:
        callback(True, [])
        return

    global _pending_permission_callbacks
    if _pending_permission_callbacks:
        _pending_permission_callbacks.append(callback)
        return
    _pending_permission_callbacks.append(callback)

    core = core_permissions(config)
    optional = [p for p in required_permissions() if p not in core]
    state = {"denied": [], "core_ok": True}

    def _finish():
        callbacks, _pending_permission_callbacks[:] = list(_pending_permission_callbacks), []
        ok, denied = state["core_ok"], list(state["denied"])
        for cb in callbacks:
            try:
                cb(ok, denied)
            except Exception:
                pass

    def _missing(perms):
        out = []
        for perm in perms:
            try:
                if not check_permission(perm):
                    out.append(perm)
            except Exception:
                out.append(perm)
        return out

    def _request(perms, on_done):
        missing = _missing(perms)
        if not missing:
            on_done()
            return

        def _on_result(permissions, grants):
            try:
                for perm, grant in zip(permissions or [], grants or []):
                    if not grant:
                        state["denied"].append(perm)
            except Exception:
                pass
            on_done()

        try:
            request_permissions(missing, _on_result)
        except Exception:
            state["denied"].extend(missing)
            on_done()

    def _after_core():
        for perm in core:
            try:
                if not check_permission(perm):
                    state["core_ok"] = False
            except Exception:
                state["core_ok"] = False
        if not state["core_ok"]:
            _finish()
            return
        _request(optional, _finish)

    try:
        _request(core, _after_core)
    except Exception:
        state["core_ok"] = True
        _finish()


# --------------------------------------------------------------------------- 服务启停
def _service_stop_flag() -> Optional[Path]:
    try:
        activity = _activity()
        return Path(activity.getFilesDir().getAbsolutePath()) / STOP_FLAG_NAME
    except Exception:
        return None


def start_foreground_service(argument: str = "monitor") -> bool:
    if not _is_android():
        return False
    try:
        flag = _service_stop_flag()
        if flag is not None and flag.exists():
            try:
                flag.unlink()
            except OSError:
                pass
        from jnius import autoclass  # type: ignore

        Service = autoclass(_service_class())
        Service.start(_activity(), argument)
        return True
    except Exception:
        return False


def stop_foreground_service() -> None:
    if not _is_android():
        return
    try:
        flag = _service_stop_flag()
        if flag is not None:
            try:
                flag.write_text("stop", encoding="utf-8")
            except OSError:
                pass
    except Exception:
        pass
    try:
        from jnius import autoclass  # type: ignore

        Service = autoclass(_service_class())
        Service.stop(_activity())
    except Exception:
        pass


def _icon_resource(context) -> int:
    try:
        from jnius import autoclass  # type: ignore

        for name in ("icon", "presplash", "ic_launcher"):
            try:
                Drawable = autoclass(f"{_package_name()}.R$drawable")
                if hasattr(Drawable, name):
                    resource = getattr(Drawable, name)
                    if isinstance(resource, int) and resource != 0:
                        return resource
            except Exception:
                continue
    except Exception:
        pass
    try:
        return int(context.getApplicationInfo().icon)
    except Exception:
        return 0


def ensure_notification_channel(context) -> None:
    try:
        sdk = _sdk_int()
        if sdk < 26:
            return
        from jnius import autoclass  # type: ignore

        Context = autoclass("android.content.Context")
        NotificationManager = autoclass("android.app.NotificationManager")
        NotificationChannel = autoclass("android.app.NotificationChannel")
        manager = context.getSystemService(Context.NOTIFICATION_SERVICE)
        channel = NotificationChannel(CHANNEL_ID, "睡眠监测运行状态", NotificationManager.IMPORTANCE_LOW)
        channel.setDescription("SleepWatcher 监测期间常驻通知")
        channel.setShowBadge(False)
        manager.createNotificationChannel(channel)
    except Exception:
        pass


def build_monitor_notification(context, title: str, text: str):
    """构造常驻通知（供 Service 与主进程更新共用）。返回 Notification 或 None。"""
    try:
        from jnius import autoclass  # type: ignore

        ensure_notification_channel(context)
        sdk = _sdk_int()
        NotificationBuilder = autoclass("android.app.Notification$Builder")
        if sdk >= 26:
            builder = NotificationBuilder(context, CHANNEL_ID)
        else:
            builder = NotificationBuilder(context)
        builder.setContentTitle(title)
        builder.setContentText(text)
        icon = _icon_resource(context)
        if icon:
            builder.setSmallIcon(icon)
        builder.setOngoing(True)
        builder.setOnlyAlertOnce(True)
        builder.setAutoCancel(False)
        try:
            Notification = autoclass("android.app.Notification")
            builder.setCategory(Notification.CATEGORY_SERVICE)
            builder.setVisibility(Notification.VISIBILITY_PUBLIC)
        except Exception:
            pass
        try:
            Intent = autoclass("android.content.Intent")
            PendingIntent = autoclass("android.app.PendingIntent")
            launch = context.getPackageManager().getLaunchIntentForPackage(context.getPackageName())
            if launch is not None:
                launch.setFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP | Intent.FLAG_ACTIVITY_SINGLE_TOP)
                flags = PendingIntent.FLAG_UPDATE_CURRENT
                if sdk >= 23:
                    flags |= PendingIntent.FLAG_IMMUTABLE
                pending = PendingIntent.getActivity(context, 0, launch, flags)
                builder.setContentIntent(pending)
        except Exception:
            pass
        return builder.build()
    except Exception:
        return None


def update_monitor_notification(text: str, title: str = "SleepWatcher 睡眠监测") -> None:
    """监测状态变化时更新同一通知 ID 的内容；PC 上为空操作。"""
    if not _is_android():
        return
    try:
        from jnius import autoclass  # type: ignore

        activity = _activity()
        context = activity.getApplicationContext()
        notification = build_monitor_notification(context, title, text)
        if notification is None:
            return
        Context = autoclass("android.content.Context")
        NotificationManager = autoclass("android.app.NotificationManager")
        manager = context.getSystemService(Context.NOTIFICATION_SERVICE)
        manager.notify(NOTIFICATION_ID, notification)
    except Exception:
        pass


# --------------------------------------------------------------------------- WakeLock / 设置跳转
def acquire_wakelock() -> bool:
    global _wake_lock
    if not _is_android():
        return False
    try:
        if _wake_lock is not None and _wake_lock.isHeld():
            return True
        from jnius import autoclass  # type: ignore

        activity = _activity()
        Context = autoclass("android.content.Context")
        PowerManager = autoclass("android.os.PowerManager")
        pm = activity.getSystemService(Context.POWER_SERVICE)
        lock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SleepWatcher::Monitor")
        lock.setReferenceCounted(False)
        lock.acquire()
        _wake_lock = lock
        return True
    except Exception:
        _wake_lock = None
        return False


def release_wakelock() -> None:
    global _wake_lock
    lock, _wake_lock = _wake_lock, None
    if lock is None:
        return
    try:
        if lock.isHeld():
            lock.release()
    except Exception:
        pass


def is_ignoring_battery_optimizations() -> Optional[bool]:
    if not _is_android():
        return None
    try:
        from jnius import autoclass  # type: ignore

        activity = _activity()
        Context = autoclass("android.content.Context")
        PowerManager = autoclass("android.os.PowerManager")
        pm = activity.getSystemService(Context.POWER_SERVICE)
        return bool(pm.isIgnoringBatteryOptimizations(activity.getPackageName()))
    except Exception:
        return None


def request_ignore_battery_optimizations() -> bool:
    """跳转「忽略电池优化」授权页；失败时退回电池优化列表。"""
    if not _is_android():
        return False
    try:
        from jnius import autoclass  # type: ignore

        activity = _activity()
        Intent = autoclass("android.content.Intent")
        Settings = autoclass("android.provider.Settings")
        Uri = autoclass("android.net.Uri")
        if is_ignoring_battery_optimizations():
            # 已忽略时打开电池优化列表，方便确认状态
            intent = Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS)
        else:
            try:
                intent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS)
                intent.setData(Uri.parse("package:" + str(activity.getPackageName())))
            except Exception:
                intent = Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS)
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        activity.startActivity(intent)
        return True
    except Exception:
        try:
            from jnius import autoclass  # type: ignore

            activity = _activity()
            Intent = autoclass("android.content.Intent")
            Settings = autoclass("android.provider.Settings")
            intent = Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS)
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            activity.startActivity(intent)
            return True
        except Exception:
            return False


def open_app_settings() -> bool:
    """打开系统「应用信息」页（权限、电池、自启动入口通常在此）。"""
    if not _is_android():
        return False
    try:
        from jnius import autoclass  # type: ignore

        activity = _activity()
        Intent = autoclass("android.content.Intent")
        Settings = autoclass("android.provider.Settings")
        Uri = autoclass("android.net.Uri")
        intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS)
        intent.setData(Uri.parse("package:" + str(activity.getPackageName())))
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        activity.startActivity(intent)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- 服务入口
def _service_main() -> None:
    from jnius import autoclass  # type: ignore

    PythonService = autoclass("org.kivy.android.PythonService")
    service = PythonService.mService
    if service is None:
        return
    try:
        service.setAutoRestartService(True)
    except Exception:
        pass
    try:
        notification = build_monitor_notification(service, "SleepWatcher 睡眠监测", "正在启动监测…")
        if notification is not None:
            sdk = _sdk_int()
            started = False
            if sdk >= 29:
                try:
                    ServiceInfo = autoclass("android.content.pm.ServiceInfo")
                    ftype = int(ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE) | int(
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
                    )
                    service.startForeground(NOTIFICATION_ID, notification, ftype)
                    started = True
                except Exception:
                    started = False
            if not started:
                service.startForeground(NOTIFICATION_ID, notification)
    except Exception:
        # 即使通知失败也让服务循环存活，主进程会再次尝试更新通知
        pass

    stop_flag = None
    try:
        stop_flag = Path(service.getFilesDir().getAbsolutePath()) / STOP_FLAG_NAME
        if stop_flag.exists():
            try:
                stop_flag.unlink()
            except OSError:
                pass
    except Exception:
        stop_flag = None

    # 常驻直到主进程写入停止标记（主进程同时调用 Service.stop）
    while True:
        if stop_flag is not None:
            try:
                if stop_flag.exists():
                    break
            except OSError:
                pass
        time.sleep(0.5)
    try:
        service.stopForeground(True)
    except Exception:
        pass
    try:
        service.stopSelf()
    except Exception:
        pass


if __name__ == "__main__" or os.environ.get("PYTHON_SERVICE_ARGUMENT") is not None:
    # 仅在 p4a Service 进程入口执行；被 main.py 导入时不会进入
    try:
        _service_main()
    except Exception:
        sys.exit(0)
