// Copyright (C) 2025 Rysertio
// Licensed under GPL 3-or any version later.

#include <string>
#include <vector>
#include <iostream>
#include "ncnn/platform.h"
#include "ncnn/benchmark.h"

#include "face.h"
#include "v4l2camera.h"
#include "raylib.h"

#include "opencv2/core/core.hpp"
#include "opencv2/imgproc/imgproc.hpp"
#include "opencv2/highgui/highgui.hpp" // Added for cv::imshow

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

// --- Unchanged Drawing Functions ---

static int draw_unsupported(cv::Mat &rgb)
{
    const char text[] = "unsupported";

    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 1.0, 1, &baseLine);

    int y = (rgb.rows - label_size.height) / 2;
    int x = (rgb.cols - label_size.width) / 2;

    cv::rectangle(rgb, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
                  cv::Scalar(255, 255, 255), -1);

    cv::putText(rgb, text, cv::Point(x, y + label_size.height),
                cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 0));

    return 0;
}

static int draw_fps(cv::Mat &rgb)
{
    // resolve moving average
    float avg_fps = 0.f;
    {
        static double t0 = 0.f;
        static float fps_history[10] = {0.f};

        double t1 = ncnn::get_current_time();
        if (t0 == 0.f)
        {
            t0 = t1;
            return 0;
        }

        float fps = 1000.f / (t1 - t0);
        t0 = t1;

        for (int i = 9; i >= 1; i--)
        {
            fps_history[i] = fps_history[i - 1];
        }
        fps_history[0] = fps;

        if (fps_history[9] == 0.f)
        {
            return 0;
        }

        for (int i = 0; i < 10; i++)
        {
            avg_fps += fps_history[i];
        }
        avg_fps /= 10.f;
    }

    char text[32];
    sprintf(text, "FPS=%.2f", avg_fps);

    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);

    int y = 0;
    int x = rgb.cols - label_size.width;

    cv::rectangle(rgb, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
                  cv::Scalar(255, 255, 255), -1);

    cv::putText(rgb, text, cv::Point(x, y + label_size.height),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));

    return 0;
}

// --- Globals ---

static Face *g_blazeface = 0;
static ncnn::Mutex lock;

// --- Linux Camera Class ---

static std::mutex g_frame_mutex;
static cv::Mat g_latest_frame;
static std::atomic<bool> g_new_frame_available(false);

class MyV4L2Camera : public V4L2Camera
{
public:
    /**
     * @brief This callback runs on the camera capture thread.
     * We do NOT do any processing or drawing here.
     * We just copy the frame to a thread-safe buffer.
     */
    virtual void on_image(const cv::Mat& rgb) const
    {
        std::lock_guard<std::mutex> guard(g_frame_mutex);
        g_latest_frame = rgb.clone(); // Must clone, `rgb` is transient
        g_new_frame_available = true;
    }
};

int main(int argc, char **argv)
{
    // --- Load Model ---
    // This logic is taken from the JNI_OnLoad and loadModel functions

    g_blazeface = new Face;

    // Model parameters (hardcoded from JNI function)
    const char *modeltype = "blazeface";
    int target_size = 192;
    bool use_gpu = false; // Default to CPU for broader compatibility
    const float mean_vals[] = {0.f, 0.f, 0.f};
    const float norm_vals[] = {1 / 255.f, 1 / 255.f, 1 / 255.f};

    // Check for GPU
    if (ncnn::get_gpu_count() > 0)
    {
        use_gpu = true;
        std::cout << "NCNN GPU support detected. Using GPU." << std::endl;
    }
    else
    {
        std::cout << "NCNN GPU not found. Using CPU." << std::endl;
    }

    // We assume the Hand::load function is overloaded or modified
    // to no longer require the Android AAssetManager,
    // and will instead load files like "palm-lite.param"
    // from the current working directory.
    {
        ncnn::MutexLockGuard g(lock);
        std::cout << "Loading model: " << modeltype << std::endl;
        g_blazeface->load(modeltype, target_size, use_gpu);
    }

    InitWindow(640, 480, "NCNN Face Detection (Raylib)");

    // --- Open Camera ---
    // This logic is taken from the openCamera JNI function
    MyV4L2Camera camera;

    // Use /dev/video0, 640x480 resolution
    if (camera.open("/dev/video0", 640, 480) != 0)
    {
        std::cerr << "Failed to open /dev/video0" << std::endl;
        delete g_blazeface;
        return -1;
    }
const int cam_width = camera.get_width();
    const int cam_height = camera.get_height();
    std::cout << "Camera opened. Press 'q' in the window to quit." << std::endl;
// --- Raylib Initialization ---
    // All graphics MUST be initialized and run on the main thread.
    InitWindow(cam_width, cam_height, "NCNN Hand Detection (Raylib)");

    // Create a raylib Image to define the format and a Texture to draw
    // We will update this texture every frame.
    // raylib natively uses RGBA, so we'll convert our frame to that.
    Image frameImage = GenImageColor(cam_width, cam_height, BLACK);
    Texture2D frameTexture = LoadTextureFromImage(frameImage);
    UnloadImage(frameImage); // We only need the texture on the GPU

    // Pre-allocate an OpenCV Mat to hold the RGBA data for conversion
    cv::Mat rgba_mat(cam_height, cam_width, CV_8UC4);

    SetTargetFPS(60); // Cap rendering FPS

    // --- Main Raylib Loop ---
    // This loop runs on the MAIN THREAD.
    while (!WindowShouldClose()) // Replaces the old cv::waitKey loop
    {
        cv::Mat frame_to_process;

        // Check if the camera thread has delivered a new frame
        if (g_new_frame_available)
        {
            // Safely get the new frame
            {
                std::lock_guard<std::mutex> guard(g_frame_mutex);
                frame_to_process = g_latest_frame; // This is a fast Mat copy (header only)
                g_new_frame_available = false;     // Consume the frame
            }
            
            // --- NCNN Processing ---
            // We do this on the main thread now.
            {
                ncnn::MutexLockGuard g(lock);
                if (g_blazeface)
                {
                    std::vector<Object> objects;
                    g_blazeface->detect(frame_to_process, objects);
                    g_blazeface->draw(frame_to_process, objects);
                }
                else
                {
                    draw_unsupported(frame_to_process);
                }
            }
            draw_fps(frame_to_process);

            // --- Graphics Update ---
            // Convert the processed (RGB) frame to RGBA for raylib
            cv::cvtColor(frame_to_process, rgba_mat, cv::COLOR_RGB2RGBA);

            // Update the GPU texture with the new pixel data
            // void* data = rgba_mat.data;
            UpdateTexture(frameTexture, rgba_mat.data);
        }

        // --- Raylib Drawing ---
        BeginDrawing();
        ClearBackground(BLACK);
        
        // Draw the texture to the screen
        DrawTexture(frameTexture, 0, 0, WHITE);
        
        EndDrawing();
    }

    // --- Cleanup ---
    CloseWindow();
    // --- Cleanup ---
    // This logic is from JNI_OnUnload and closeCamera
    std::cout << "Closing camera..." << std::endl;
    camera.close();

    {
        ncnn::MutexLockGuard g(lock);
        delete g_blazeface;
        g_blazeface = 0;
    }

    std::cout << "Done." << std::endl;

    return 0;
}