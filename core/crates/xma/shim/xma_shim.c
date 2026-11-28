// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
    if (!xma) return NULL;
    xma->context = avcodec_alloc_context3(codec);
    if (!xma->context) {
        free(xma);
        return NULL;
    }
    av_channel_layout_default(&xma->context->ch_layout, channels);
    xma->context->sample_rate = sample_rate;
    // XMA2WAVEFORMATEX (34 bytes): one stream, no channel mask
    xma->context->extradata = av_mallocz(34 + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!xma->context->extradata) {
        avcodec_free_context(&xma->context);
        free(xma);
        return NULL;
    }
    xma->context->extradata_size = 34;
    xma->context->extradata[0] = 1;
    xma->packet = av_packet_alloc();
    xma->frame = av_frame_alloc();
    if (!xma->packet || !xma->frame || avcodec_open2(xma->context, codec, NULL) < 0) {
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

// The end of a stream: the frames the decoder still holds (its overlap with the next frame,
// which never comes) are taken out with an empty packet, then the decoder is made ready for a
// new stream. Writes them as frey_xma_decode does; the floats written or a negative error.
int frey_xma_drain(FreyXma *xma, float *out, int capacity) {
    int result = avcodec_send_packet(xma->context, NULL);
    if (result < 0 && result != AVERROR_EOF) return result;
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
    avcodec_flush_buffers(xma->context);
    return written;
}

// Frame by frame: frey_xma_send hands the decoder one packet, frey_xma_receive takes the next
// frame out of it (512 samples a channel), decoding it then and no earlier, so a caller that
// stops receiving has consumed the stream only up to the frames it took.
//
// Sends one 2048-byte packet. 0, or a negative FFmpeg error (AVERROR(EAGAIN): the last
// packet still has frames to receive).
int frey_xma_send(FreyXma *xma, const uint8_t *data, int size) {
    uint8_t *copy = av_malloc(size + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!copy) return -1;
    memcpy(copy, data, size);
    memset(copy + size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
    av_packet_unref(xma->packet);
    if (av_packet_from_data(xma->packet, copy, size) < 0) {
        av_free(copy);
        return -1;
    }
    return avcodec_send_packet(xma->context, xma->packet);
}

// The next decoded frame, interleaved, up to `capacity` floats. The floats written; 0 when the
// decoder needs another packet first; a negative FFmpeg error otherwise.
int frey_xma_receive(FreyXma *xma, float *out, int capacity) {
    int result = avcodec_receive_frame(xma->context, xma->frame);
    if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) return 0;
    if (result < 0) return result;
    int channels = xma->frame->ch_layout.nb_channels;
    int written = 0;
    for (int i = 0; i < xma->frame->nb_samples; i++) {
        for (int c = 0; c < channels; c++) {
            if (written < capacity)
                out[written++] = ((const float *)xma->frame->extended_data[c])[i];
        }
    }
    av_frame_unref(xma->frame);
    return written;
}

// Forgets the stream so far (a title moved the read position): the next packet starts anew.
void frey_xma_flush(FreyXma *xma) {
    avcodec_flush_buffers(xma->context);
}

void frey_xma_close(FreyXma *xma) {
    if (!xma) return;
    avcodec_free_context(&xma->context);
    av_packet_free(&xma->packet);
    av_frame_free(&xma->frame);
    free(xma);
}
