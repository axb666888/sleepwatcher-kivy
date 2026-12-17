package org.sleepwatcher;

import android.media.AudioRecord;

/**
 * Small Java bridge for python-for-android audio capture.
 *
 * pyjnius 1.7.0 cannot pass a Python sequence as a short[] method argument:
 * its array converter builds an Object[] instead, so AudioRecord.read(short[], ...)
 * can never be called from Python. This class allocates the short[] on the Java
 * side and converts the captured samples into a little-endian PCM16 byte[],
 * which pyjnius does convert back to a native ByteArray.
 */
public final class AudioBridge {

    private AudioBridge() {
    }

    /**
     * Reads up to {@code shorts} 16-bit samples from {@code rec}.
     *
     * @return little-endian PCM16 bytes (2 bytes per sample), or null when the
     *         recorder returned no data or reported an error.
     */
    public static byte[] read(AudioRecord rec, int shorts) {
        if (rec == null || shorts <= 0) {
            return null;
        }
        short[] buf = new short[shorts];
        int n = rec.read(buf, 0, shorts);
        if (n <= 0) {
            return null;
        }
        byte[] out = new byte[n * 2];
        for (int i = 0; i < n; i++) {
            short s = buf[i];
            out[i * 2] = (byte) (s & 0xff);
            out[i * 2 + 1] = (byte) ((s >> 8) & 0xff);
        }
        return out;
    }
}
