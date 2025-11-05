#include "v4l2camera.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <iostream>

#include "opencv2/imgproc.hpp"

V4L2Camera::V4L2Camera() : fd_(-1), is_capturing_(false) {}

V4L2Camera::~V4L2Camera()
{
    close();
}

int V4L2Camera::xioctl(int fd, unsigned long request, void* arg)
{
    int r;
    do
    {
        r = ioctl(fd, request, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

int V4L2Camera::open(const std::string& device_path, int req_width, int req_height)
{
    if (is_opened())
    {
        close();
    }

    fd_ = ::open(device_path.c_str(), O_RDWR | O_NONBLOCK, 0);
    if (fd_ == -1)
    {
        perror("Failed to open camera device");
        return -1;
    }

    // 1. Query capabilities
    v4l2_capability cap;
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) == -1)
    {
        perror("Failed to query capabilities");
        ::close(fd_);
        fd_ = -1;
        return -1;
    }

    if (!(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE))
    {
        fprintf(stderr, "Device does not support video capture\n");
        ::close(fd_);
        fd_ = -1;
        return -1;
    }
    if (!(cap.capabilities & V4L2_CAP_STREAMING))
    {
        fprintf(stderr, "Device does not support streaming\n");
        ::close(fd_);
        fd_ = -1;
        return -1;
    }

    // 2. Set format (try YUYV first, then MJPEG)
    v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = req_width;
    fmt.fmt.pix.height = req_height;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_INTERLACED;

    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) == -1)
    {
        // Try MJPEG
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
        if (xioctl(fd_, VIDIOC_S_FMT, &fmt) == -1)
        {
            perror("Failed to set video format (tried YUYV and MJPEG)");
            ::close(fd_);
            fd_ = -1;
            return -1;
        }
    }
    
    // Store actual dimensions and format
    width_ = fmt.fmt.pix.width;
    height_ = fmt.fmt.pix.height;
    pixel_format_ = fmt.fmt.pix.pixelformat;

    char fmt_str[5];
    memcpy(fmt_str, &pixel_format_, 4);
    fmt_str[4] = 0;
    printf("NdkCamera: Opened %s @ %dx%d, format: %s\n", device_path.c_str(), width_, height_, fmt_str);


    // 3. Request buffers
    v4l2_requestbuffers reqbuf;
    memset(&reqbuf, 0, sizeof(reqbuf));
    reqbuf.count = 4; // Request 4 buffers
    reqbuf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    reqbuf.memory = V4L2_MEMORY_MMAP;

    if (xioctl(fd_, VIDIOC_REQBUFS, &reqbuf) == -1)
    {
        perror("Failed to request buffers");
        ::close(fd_);
        fd_ = -1;
        return -1;
    }

    if (reqbuf.count < 2)
    {
        fprintf(stderr, "Insufficient buffer memory\n");
        ::close(fd_);
        fd_ = -1;
        return -1;
    }

    buffers_.resize(reqbuf.count);

    // 4. Map buffers
    for (unsigned int i = 0; i < reqbuf.count; ++i)
    {
        v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;

        if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) == -1)
        {
            perror("Failed to query buffer");
            // ... cleanup mmap'd buffers ...
            ::close(fd_);
            fd_ = -1;
            return -1;
        }

        buffers_[i].length = buf.length;
        buffers_[i].start = mmap(NULL, buf.length,
                                 PROT_READ | PROT_WRITE, MAP_SHARED,
                                 fd_, buf.m.offset);

        if (buffers_[i].start == MAP_FAILED)
        {
            perror("Failed to mmap buffer");
            // ... cleanup mmap'd buffers ...
            ::close(fd_);
            fd_ = -1;
            return -1;
        }
    }

    // 5. Queue buffers
    for (unsigned int i = 0; i < buffers_.size(); ++i)
    {
        v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;

        if (xioctl(fd_, VIDIOC_QBUF, &buf) == -1)
        {
            perror("Failed to queue buffer");
            // ... cleanup ...
            ::close(fd_);
            fd_ = -1;
            return -1;
        }
    }

    // 6. Start streaming
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) == -1)
    {
        perror("Failed to start streaming");
        // ... cleanup ...
        ::close(fd_);
        fd_ = -1;
        return -1;
    }

    // 7. Start capture thread
    is_capturing_ = true;
    capture_thread_ = std::thread(&V4L2Camera::capture_loop, this);

    return 0;
}

void V4L2Camera::close()
{
    if (!is_opened())
    {
        return;
    }

    is_capturing_ = false;

    if (capture_thread_.joinable())
    {
        capture_thread_.join();
    }

    if (fd_ != -1)
    {
        v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(fd_, VIDIOC_STREAMOFF, &type); // Errors ignored on close

        for (auto& buf : buffers_)
        {
            if (buf.start)
            {
                munmap(buf.start, buf.length);
            }
        }
        buffers_.clear();

        ::close(fd_);
        fd_ = -1;
    }
    printf("NdkCamera: Closed\n");
}

bool V4L2Camera::is_opened() const
{
    return fd_ != -1 && is_capturing_;
}

void V4L2Camera::capture_loop()
{
    while (is_capturing_)
    {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(fd_, &fds);

        // Set a timeout
        timeval tv;
        tv.tv_sec = 2;
        tv.tv_usec = 0;

        // Wait for a frame to be ready
        int r = select(fd_ + 1, &fds, NULL, NULL, &tv);

        if (r == -1)
        {
            if (errno == EINTR) continue;
            perror("select error");
            break;
        }
        if (r == 0)
        {
            fprintf(stderr, "select timeout\n");
            continue;
        }

        if (!is_capturing_) break;

        // Dequeue buffer
        v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;

        if (xioctl(fd_, VIDIOC_DQBUF, &buf) == -1)
        {
            if (errno == EAGAIN) continue;
            perror("Failed to dequeue buffer");
            break;
        }

        // Process the frame
        cv::Mat rgb_frame;
        void* data = buffers_[buf.index].start;

        if (pixel_format_ == V4L2_PIX_FMT_YUYV)
        {
            cv::Mat yuyv_mat(height_, width_, CV_8UC2, data);
            cv::cvtColor(yuyv_mat, rgb_frame, cv::COLOR_YUV2RGB_YUYV);
        }
        else if (pixel_format_ == V4L2_PIX_FMT_MJPEG)
        {
            std::cout << "Chudling pong";
        }

        // Call the virtual callback
        if (!rgb_frame.empty())
        {
            on_image(rgb_frame);
        }

        // Re-queue the buffer
        if (xioctl(fd_, VIDIOC_QBUF, &buf) == -1)
        {
            perror("Failed to re-queue buffer");
            break;
        }
    }
}

// Base implementation is empty, to be overridden by a subclass
void V4L2Camera::on_image(const cv::Mat& rgb) const
{
    // __android_log_print(ANDROID_LOG_WARN, "NdkCamera", "on_image base called");
    // (Do nothing)
}