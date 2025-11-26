#define _USE_MATH_DEFINES

#include <windows.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <vector>
#include <string>

#define BMP_FILE_TYPE 0x4D42
#define BMP_BIT_COUNT 24

using namespace std;
using GaussianKernel   = vector<vector<double>>;
using HighResTimePoint = std::chrono::high_resolution_clock::time_point;

struct ProgramArgs
{
    string input;
    string output;

    int radius;
    int threads;
    int processors;
    int availableProcessors;
};

struct GaussianBlurParams
{
    const vector<uint8_t>* src;
    const vector<vector<double>>* kernel;
    vector<uint8_t>* dst;

    int width, height, bpp;
    int xStart, xEnd;
    int radius;
};

#pragma pack(push, 1)
struct BMPFileHeader 
{
    uint16_t bfType;        // File type ("BM")
    uint32_t bfSize;        // File size in bytes
    uint16_t bfReserved1;   // Reserved (must be 0)
    uint16_t bfReserved2;   // Reserved (must be 0)
    uint32_t bfOffBits;     // Offset to pixel data
};

struct BMPInfoHeader 
{
    uint32_t biSize;          // Size of this header (40 bytes)
    int32_t  biWidth;         // Image width in pixels
    int32_t  biHeight;        // Image height in pixels
    uint16_t biPlanes;        // Number of color planes (must be 1)
    uint16_t biBitCount;      // Bits per pixel (1, 4, 8, 16, 24, 32)
    uint32_t biCompression;   // Compression type (0 = none)
    uint32_t biSizeImage;     // Image size (can be 0 for uncompressed)
    int32_t  biXPelsPerMeter; // Horizontal resolution (pixels per meter)
    int32_t  biYPelsPerMeter; // Vertical resolution (pixels per meter)
    uint32_t biClrUsed;       // Number of colors in the palette
    uint32_t biClrImportant;  // Important colors
};
#pragma pack(pop)

HighResTimePoint start;

double Gaussian(int x, int y, double sigma) 
{
    return (1.0 / (2.0 * M_PI * sigma * sigma)) * exp(-(x * x + y * y) / (2 * sigma * sigma));
}

vector<vector<double>> GenerateKernel(int radius) 
{
    int kernel_size = 2 * radius + 1;
    vector<vector<double>> kernel(kernel_size, vector<double>(kernel_size, 0.0));

    double sigma = radius / 3.0;
    double sum = 0;

    for (int i = -radius; i <= radius; i++) 
    {
        for (int j = -radius; j <= radius; j++) 
        {
            double value = Gaussian(i, j, sigma);
            kernel[i + radius][j + radius] = value;
            sum += value;
        }
    }

    for (int i = 0; i < kernel_size; i++) 
    {
        for (int j = 0; j < kernel_size; j++) 
        {
            kernel[i][j] /= sum;
        }
    }

    return kernel;
}

uint8_t* PixelAt(
    vector<uint8_t>& data,
    int x, int y,
    int size, int bpp)
{
    return &data[(y * size + x) * bpp];
}

const uint8_t* PixelAt(
    const vector<uint8_t>& data, 
    int x, 
    int y,
    int width, int bpp) 
{
    return &data[(y * width + x) * bpp];
}

void WriteBMP(
    BMPFileHeader& fileHeader,
    BMPInfoHeader& infoHeader,
    vector<uint8_t>& pixelBuffer,
    ofstream& file)
{
    file.write(reinterpret_cast<const char*>(&fileHeader), sizeof(BMPFileHeader));
    file.write(reinterpret_cast<const char*>(&infoHeader), sizeof(BMPInfoHeader));

    size_t bPixel  = infoHeader.biBitCount / 8;
    size_t rowSize = infoHeader.biWidth * bPixel;
    size_t padding = (4 - (rowSize % 4)) % 4;

    vector<uint8_t> padvec(padding, 0);

    for (int y = 0; y < infoHeader.biHeight; y++) 
    {
        file.write(reinterpret_cast<const char*>(PixelAt(pixelBuffer, 0, y, infoHeader.biWidth, bPixel)), rowSize);
        file.write(reinterpret_cast<const char*>(padvec.data()), padding);
    }
}

bool ReadHeader(
    BMPFileHeader& fileHeader, 
    BMPInfoHeader& infoHeader, 
    ifstream& file) 
{
    file.read(reinterpret_cast<char*>(&fileHeader), sizeof(BMPFileHeader));
    file.read(reinterpret_cast<char*>(&infoHeader), sizeof(BMPInfoHeader));

    bool valid = fileHeader.bfType == BMP_FILE_TYPE && infoHeader.biBitCount == BMP_BIT_COUNT;
    return valid;
}

bool LoadBMP(
    BMPFileHeader& fileHeader, 
    BMPInfoHeader& infoHeader, 
    vector<uint8_t>& pixelBuffer,
    ifstream& file)
{
    if (!ReadHeader(fileHeader, infoHeader, file))
    {
        return false;
    }

    size_t bufferSize = infoHeader.biWidth * infoHeader.biHeight * infoHeader.biBitCount / 8;
    pixelBuffer.resize(bufferSize);

    file.seekg(fileHeader.bfOffBits, ios::beg);
    size_t bPixel  = infoHeader.biBitCount / 8;
    size_t rowSize = infoHeader.biWidth * bPixel;
    size_t padding = (4 - (rowSize % 4)) % 4;

    for (int y = 0; y < infoHeader.biHeight; y++) 
    {
        file.read(reinterpret_cast<char*>(PixelAt(pixelBuffer, 0, y, infoHeader.biWidth, bPixel)), rowSize);
        file.seekg(padding, ios::cur);
    }

    return true;
}

void GaussianBlur(GaussianBlurParams* params)
{
    int radius = params->radius;
    int width  = params->width;
    int height = params->height;
    int bpp    = params->bpp;

    const auto& kernel = *params->kernel;
    const auto& src    = *params->src;
    auto& dst          = *params->dst;

    for (int x = params->xStart; x < params->xEnd; ++x)
    {
        for (int y = 0; y < height; ++y)
        {
            double sumB = 0;
            double sumG = 0;
            double sumR = 0;

            for (int ky = -radius; ky <= radius; ky++)
            {
                int ny = min(max(y + ky, 0), height - 1);
                for (int kx = -radius; kx <= radius; kx++)
                {
                    int nx = min(max(x + kx, 0), width - 1);
                    const uint8_t* pPix = PixelAt(src, nx, ny, width, bpp);
                    double weight = kernel[ky + radius][kx + radius];

                    sumB += pPix[0] * weight;
                    sumG += pPix[1] * weight;
                    sumR += pPix[2] * weight;
                }
            }

            uint8_t* dPix = PixelAt(dst, x, y, width, bpp);
            dPix[0] = sumB;
            dPix[1] = sumG;
            dPix[2] = sumR;
        }
    }
}

DWORD WINAPI BlurWorker(LPVOID lpParam)
{
    GaussianBlurParams* params = static_cast<GaussianBlurParams*>(lpParam);
    GaussianBlur(params);
    return 0;
}

void CreateThreads(
    const BMPInfoHeader& infoHeader,
    vector<HANDLE>& handles,
    vector<GaussianBlurParams>& params,
    vector<uint8_t>& srcBuffer,
    vector<uint8_t>& dstBuffer,
    GaussianKernel&  kernelBuffer,
    int threads,
    int radius)
{
    int width  = infoHeader.biWidth;
    int height = infoHeader.biHeight;
    int bpp    = infoHeader.biBitCount / 8;

    int blurSegment;
    int div = width / threads;
    int rem = width % threads;
    int x   = 0;

    for (int i = 0; i < threads; i++) {
        blurSegment = div + (i < rem ? 1 : 0);
        params[i]   = { &srcBuffer, &kernelBuffer, &dstBuffer, width, height, bpp, x, x + blurSegment, radius };
        handles[i]  = CreateThread(nullptr, 0, BlurWorker, &params[i], 0, nullptr);
        x += blurSegment;
    }
}

bool ParseArgv(int argc, char** argv, ProgramArgs& args)
{
    if (argc < 5)
    {
        cerr << "Usage: blur.exe input.bmp out.bmp radius threads [processors]" << endl;
        return false;
    }

    auto mStoi = [](const char* arg, int& result) 
    {
        try
        {
            result = std::stoi(arg);
            return true;
        }
        catch (const exception& ex)
        {
            return false;
        }
    };

    int threads;
    int radius;
    int processors;

    SYSTEM_INFO sys;
    GetSystemInfo(&sys);

    threads    = sys.dwNumberOfProcessors;
    processors = sys.dwNumberOfProcessors;
    radius     = 20;

    if (mStoi(argv[3], radius))
    {
        if (radius <= 0)
            radius = 20;
    }
    if (mStoi(argv[4], threads))
    {
        if (threads <= 0)
        {
            threads = sys.dwNumberOfProcessors;
        }
    }
    if (argc == 6)
    {
        if (mStoi(argv[5], processors))
        {
            if (processors <= 0 || processors > sys.dwNumberOfProcessors)
            {
                processors = sys.dwNumberOfProcessors;
            }
        }
    }

    args.input      = argv[1];
    args.output     = argv[2];
    args.radius     = radius;
    args.threads    = threads;
    args.processors = processors;
    args.availableProcessors = sys.dwNumberOfProcessors;

    return true;
}

DWORD_PTR GetAffinityMask()
{
    HANDLE hProcess = GetCurrentProcess();
    DWORD_PTR procAffinity;
    DWORD_PTR sysAffinity;

    GetProcessAffinityMask(hProcess, &procAffinity, &sysAffinity);

    return procAffinity;
}

bool SetAffinityMask(const ProgramArgs& args, DWORD_PTR& mask)
{
    if (args.processors < args.availableProcessors)
    {
        mask = 0x0;
        HANDLE hProcess = GetCurrentProcess();

        for (int i = 0; i < args.processors; i++)
        {
            mask |= static_cast<DWORD_PTR>((1 << i));
        }
        return SetProcessAffinityMask(hProcess, mask);
    }
    return true;
}

long long GetElapsedTime()
{
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
}

int main(int argc, char** argv) 
{
    start = chrono::high_resolution_clock::now();
    ProgramArgs args;
    if (!ParseArgv(argc, argv, args))
    {
        return EXIT_FAILURE;
    }

    DWORD_PTR procAffinity = GetAffinityMask();
    SetAffinityMask(args, procAffinity);

    int threads    = args.threads;
    int radius     = args.radius;
    int processors = args.processors;

    std::cout << "Number of threads: " << threads << endl;
    if (args.processors < args.availableProcessors)
    {
        cout << "Running on " << args.processors << " processors" << endl;
        cout << "Affinity mask: " << procAffinity << endl;
    }
    else
    {
        cout << "Running on all available processors" << endl;
    }

    ifstream inFile(args.input,   ios::binary);
    ofstream outFile(args.output, ios::binary);

    if (!inFile)
    {
        cerr << "Error opening input file" << endl;
        return EXIT_FAILURE;
    }
    if (!outFile)
    {
        cerr << "Error opening output file" << endl;
        return EXIT_FAILURE;
    }

    BMPFileHeader fileHeader;
    BMPInfoHeader infoHeader;

    vector<uint8_t> srcBuffer;
    vector<uint8_t> dstBuffer;

    LoadBMP(fileHeader, infoHeader, srcBuffer, inFile);
    dstBuffer.resize(srcBuffer.size());

    GaussianKernel kernel = GenerateKernel(radius);

    if (threads > 1)
    {
        for (int i = 0; i < 3; i++)
        {
            cout << "Blurring the bmp on " << threads << " threads" << endl;
            vector<HANDLE> handles(threads);
            vector<GaussianBlurParams> params(threads);

            CreateThreads(
                infoHeader,
                handles,
                params,
                srcBuffer,
                dstBuffer,
                kernel,
                threads,
                radius
            );

            WaitForMultipleObjects(threads, handles.data(), TRUE, INFINITE);
            for (auto hThread : handles)
            {
                if (hThread != NULL)
                {
                    CloseHandle(hThread);
                }
            }

            if (GetElapsedTime() >= 500)
            {
                break;
            }
        }
    }
    else
    {
        cout << "Blurring the bmp on 1 thread" << endl;
        GaussianBlurParams params = { 
            &srcBuffer, 
            &kernel, 
            &dstBuffer, 
            infoHeader.biWidth, 
            infoHeader.biHeight,
            infoHeader.biBitCount / 8, 
            0,
            infoHeader.biWidth, 
            radius 
        };
        GaussianBlur(&params);
    }

    WriteBMP(fileHeader, infoHeader, dstBuffer, outFile);

    inFile.close();
    outFile.close();

    std::cout << "Execution time is " << GetElapsedTime() << " ms" << endl;
    return EXIT_SUCCESS;
}