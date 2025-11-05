#pragma once

#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <linux/videodev2.h>
#include "opencv2/core/core.hpp"

// A simple V4L2 mmap buffer structure
struct V4L2Buffer
{
    void* start = nullptr;
    size_t length = 0;
};

class V4L2Camera
{
public:
    V4L2Camera();
    virtual ~V4L2Camera();

    /**
     * @brief Opens a V4L2 camera device.
     * @param device_path Path to the device, e.g., "/dev/video0".
     * @param req_width   Requested frame width.
     * @param req_height  Requested frame height.
     * @return 0 on success, -1 on failure.
     */
    int open(const std::string& device_path = "/dev/video0", int req_width = 640, int req_height = 480);

    /**
     * @brief Closes the camera device and stops the capture thread.
     */
    void close();

    /**
     * @brief Checks if the camera is currently streaming.
     * @return true if streaming, false otherwise.
     */
    bool is_opened() const;

    /**
     * @brief Virtual callback function that will be called from the capture thread
     * with a new RGB frame. Override this in a subclass.
     * @param rgb The newly captured frame in 8-bit, 3-channel RGB format.
     */
    virtual void on_image(const cv::Mat& rgb) const;

    int get_width() const { return width_; }
    int get_height() const { return height_; }

private:
    /**
     * @brief The main function for the capture thread.
     */
    void capture_loop();

    /**
     * @brief Helper function to perform an ioctl call with retry on EINTR.
     */
    static int xioctl(int fd, unsigned long request, void* arg);

    int fd_ = -1; // File descriptor for the camera
    int width_ = 0;
    int height_ = 0;
    __u32 pixel_format_ = 0; // V4L2_PIX_FMT_YUYV or V4L2_PIX_FMT_MJPEG

    std::vector<V4L2Buffer> buffers_; // mmap'd buffers
    std::atomic<bool> is_capturing_ {false};
    std::thread capture_thread_;
};
