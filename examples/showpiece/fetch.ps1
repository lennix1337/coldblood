# Downloads the models, surfaces and skies of this film and of examples/launch from Poly Haven (CC0, https://polyhaven.com).
#   ./fetch.ps1 -Out assets
param([string]$Out = "$PSScriptRoot\assets")
$ErrorActionPreference = 'Stop'
# .NET resolves relative paths against the process, not against the current location.
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$agent = 'coldblood-showpiece'
$models = @{
    '4k' = 'dutch_ship_large_01', 'Camera_01', 'vintage_pocket_watch', 'seadogs_compass'
    '2k' = 'WoodenTable_01', 'filmstrip_projector_8mm', 'book_encyclopedia_set_01', 'wooden_bookshelf_worn', 'ArmChair_01',
        'vintage_grandfather_clock_01', 'round_spectacles', 'magnifying_glass_01', 'GothicCabinet_01', 'ornate_mirror_01',
        'hanging_picture_frame_01', 'marble_bust_01', 'vintage_suitcase', 'brass_goblets', 'vintage_binocular'
}
$surfaces = 'beige_wall_001', 'herringbone_parquet', 'brown_leather', 'dirty_carpet'
$skies = @{ '4k' = 'qwantani_sunset_puresky', 'photo_studio_loft_hall' }

function Save($url, $path) {
    if (Test-Path $path) { return }
    New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
    curl.exe -fsSL --retry 3 -A $agent -o "$path.part" $url
    if ($LASTEXITCODE) { throw "Could not download $url" }
    Move-Item -Force "$path.part" $path
}
function Files($id) { Invoke-RestMethod -UserAgent $agent "https://api.polyhaven.com/files/$id" }

foreach ($size in $models.Keys) {
    foreach ($id in $models[$size]) {
        if (Test-Path "$Out\$id\$id.gltf") { continue }
        $gltf = (Files $id).gltf.$size.gltf
        foreach ($f in $gltf.include.PSObject.Properties) { Save $f.Value.url "$Out\$id\$($f.Name)" }
        Save $gltf.url "$Out\$id\$id.gltf"
        Write-Output "$id $size"
    }
}
foreach ($id in $surfaces) {
    $f = Files $id
    foreach ($map in 'Diffuse', 'nor_gl', 'arm') { Save $f.$map.'2k'.jpg.url "$Out\surfaces\${id}_$map.jpg" }
    Write-Output $id
}
foreach ($size in $skies.Keys) { foreach ($id in $skies[$size]) { Save (Files $id).hdri.$size.hdr.url "$Out\$id.hdr"; Write-Output $id } }

# The maker's name on the lens ring becomes ours.
Add-Type -AssemblyName System.Drawing
$ring = Join-Path $Out "Camera_01\textures\Camera_01_lens_body_diff_4k.jpg"
if (!(Test-Path "$ring.done")) {
    # Drawn from a copy of the download, so that an interrupted run never draws over its own work.
    if (!(Test-Path "$ring.original")) {
        Copy-Item -Force $ring "$ring.copy"
        Move-Item "$ring.copy" "$ring.original"
    }
    $source = [Drawing.Image]::FromFile("$ring.original")
    $picture = New-Object Drawing.Bitmap $source
    $source.Dispose()
    $g = [Drawing.Graphics]::FromImage($picture)
    $g.TextRenderingHint = "AntiAlias"
    $g.FillRectangle((New-Object Drawing.SolidBrush $picture.GetPixel(1560, 880)), 70, 858, 882, 56)
    $font = New-Object Drawing.Font "Bahnschrift", 52, ([Drawing.FontStyle]::Bold), ([Drawing.GraphicsUnit]::Pixel)
    $x = 86
    foreach ($letter in "COLDBLOOD".ToCharArray()) { $g.DrawString("$letter", $font, [Drawing.Brushes]::White, $x, 860); $x += 44 }
    $g.Dispose()
    $picture.Save("$ring.part", [Drawing.Imaging.ImageFormat]::Jpeg)
    $picture.Dispose()
    Move-Item -Force "$ring.part" $ring
    New-Item -ItemType File "$ring.done" | Out-Null
}
