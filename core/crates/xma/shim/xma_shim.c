// A thin layer over FFmpeg's XMA2 decoder for Frey: one decoder per XMA stream (one hardware
// context: 1 or 2 channels). Rust sees only these functions, not FFmpeg's structures.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/log.h>

typedef struct FreyXma {
    AVCodecContext *context;
    AVPacket *packet;
    AVFrame *frame;
} FreyXma;

FreyXma *frey_xma_open(int channels, int sample_rate) {
    av_log_set_level(AV_LOG_QUIET);
    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_XMA2);
    if (!codec) return NULL;
    FreyXma *xma = calloc(1, sizeof(FreyXma));
    xma->context = avcodec_alloc_context3(codec);
    av_channel_layout_default(&xma->context->ch_layout, channels);
    xma->context->sample_rate = sample_rate;
    // XMA2WAVEFORMATEX (34 bytes): one stream, no channel mask
    xma->context->extradata = av_mallocz(34 + AV_INPUT_BUFFER_PADDING_SIZE);
    xma->context->extradata_size = 34;
    xma->context->extradata[0] = 1;
    xma->packet = av_packet_alloc();
    xma->frame = av_frame_alloc();
    if (avcodec_open2(xma->context, codec, NULL) < 0) {
        avcodec_free_context(&xma->context);
        av_packet_free(&xma->packet);
        av_frame_free(&xma->frame);
        free(xma);
        return NULL;
    }
    return xma;
}

// Decodes one 2048-byte XMA packet; writes interleaved float samples (frames × channels) to
// `out` up to `capacity` floats. Returns the floats written, or a negative FFmpeg error.
int frey_xma_decode(FreyXma *xma, const uint8_t *data, int size, float *out, int capacity) {
    uint8_t *copy = av_malloc(size + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!copy) return -1;
    memcpy(copy, data, size);
    memset(copy + size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
    av_packet_unref(xma->packet);
    if (av_packet_from_data(xma->packet, copy, size) < 0) {
        av_free(copy);
        return -1;
    }
    int result = avcodec_send_packet(xma->context, xma->packet);
    if (result < 0) return result;
    int written = 0;
    while (avcodec_receive_frame(xma->context, xma->frame) >= 0) {
        int channels = xma->frame->ch_layout.nb_channels;
        for (int i = 0; i < xma->frame->nb_samples; i++) {
            for (int c = 0; c < channels; c++) {
                if (written < capacity)
                    out[written++] = ((const float *)xma->frame->extended_data[c])[i];
            }
        }
        av_frame_unref(xma->frame);
    }
    return written;
}

void frey_xma_close(FreyXma *xma) {
    if (!xma) return;
    avcodec_free_context(&xma->context);
    av_packet_free(&xma->packet);
    av_frame_free(&xma->frame);
    free(xma);
}
