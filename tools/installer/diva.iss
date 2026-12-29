; DIVA's Windows installer (Inno Setup 7). tools/installer/build.py makes the folder it packs and calls the compiler with
; AppName, AppFullName, AppVersion, Stage (that folder) and Build (the pictures).
;
; It installs for one person, without administrator rights: DIVA keeps what it compiles and the training tools in its own
; folder. The person's work is in Documents\DIVA, which neither this nor the uninstaller touches.

; (a trial build gives its own AppKey and Mutex, so it never meets an installed DIVA)
#ifndef AppKey
#define AppKey "{{6E0B7C1C-52B6-4C0E-9C7A-D1FA0C5E7A10}"
#endif
#ifndef Mutex
#define Mutex "DIVA.PathologyWorkbench"
#endif
; (what sets up model training; a trial build gives a stand-in)
#ifndef TrainExe
#define TrainExe "{app}\python\python.exe"
#define TrainArgs "-E -s -m workbench.training_tools"
#endif

[Setup]
AppId={#AppKey}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Pathology DIVA
AppComments={#AppFullName}
VersionInfoVersion={#AppVersion}
VersionInfoDescription={#AppName} {#AppVersion} installer
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
AppMutex={#Mutex}
SetupIconFile={#Stage}\workbench\assets\brand\diva.ico
UninstallDisplayIcon={app}\workbench\assets\brand\diva.ico
UninstallDisplayName={#AppName}
WizardStyle=modern dynamic
WizardImageFile={#Build}\wizard.bmp
WizardSmallImageFile={#Build}\wizard-small.png
WizardImageFileDynamicDark={#Build}\wizard.bmp
WizardSmallImageFileDynamicDark={#Build}\wizard-small.png
OutputBaseFilename={#AppName}-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=2

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Messages]
WelcomeLabel2=This will install [name/ver] on your computer.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; an older version's files, so none is left between the new ones (the training tools stay). Usually SetAside has moved them
; already, which takes no time; deleting them here can take minutes on a hard drive, with nothing moving on screen
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\workbench"
Type: filesandordirs; Name: "{app}\licenses"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
; -E -s: another Python's settings on this computer (PYTHONPATH, packages of the person's own) don't reach DIVA
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-E -s -m workbench"; WorkingDir: "{app}"; IconFilename: "{app}\workbench\assets\brand\diva.ico"; Comment: "{#AppFullName}"; AppUserModelID: "DIVA.PathologyWorkbench"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-E -s -m workbench"; WorkingDir: "{app}"; IconFilename: "{app}\workbench\assets\brand\diva.ico"; Comment: "{#AppFullName}"; AppUserModelID: "DIVA.PathologyWorkbench"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-E -s -m workbench"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; what DIVA made in its own folder since (compiled code, the training tools), and what a failed training setup left
Type: files; Name: "{app}\setup-training.log"
Type: filesandordirs; Name: "{app}\.old"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\workbench"
Type: filesandordirs; Name: "{app}\.venv-train"
Type: filesandordirs; Name: "{app}\.venv-train.part"
Type: dirifempty; Name: "{app}"

[Code]
{ Model training (PyTorch for NVIDIA cards) is chosen on a page of its own and downloaded as the installation's second part, by
  DIVA's own code (workbench\training_tools.py), which says how far it is in a file. DIVA is already installed by then, so
  skipping it or a failed download costs nothing: the Train tab offers it too. }
var
  ChoicePage: TInputOptionWizardPage;
  TrainPage: TOutputProgressWizardPage;
  SkipButton: TNewButton;
  Skipped: Boolean;

{ (Windows' list of display adapters: looking for nvidia-smi.exe from here misses it on some computers that have it.) }
function HasCard: Boolean;
var
  Names: TArrayOfString;
  I: Integer;
  Adapters, Maker: String;
begin
  Result := False;
  Adapters := 'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}';
  if RegGetSubkeyNames(HKLM64, Adapters, Names) then
    for I := 0 to GetArrayLength(Names) - 1 do
      if RegQueryStringValue(HKLM64, Adapters + '\' + Names[I], 'ProviderName', Maker) and (Pos('nvidia', Lowercase(Maker)) > 0) then
        Result := True;
end;

function HasTraining: Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\.venv-train\Scripts\python.exe'));
end;

procedure SkipClick(Sender: TObject);
begin
  Skipped := True;
  SkipButton.Enabled := False;
end;

procedure InitializeWizard;
var
  Card: Boolean;
  Later: String;
begin
  { (a list as on the installer's own pages: separate radio buttons don't show which is chosen in the dark style) }
  Card := HasCard;
  if Card then
    Later := ' You can add model training later, from the Train tab in DIVA.';
  ChoicePage := CreateInputOptionPage(wpSelectDir, 'Model Training', 'Do you want to train your own AI models?', '', True, False);
  with ChoicePage.CheckListBox do
  begin
    AddRadioButton('DIVA only', '', 0, not Card, True, nil);
    AddGroup('View and annotate slides, find nuclei, find similar tissue, classify and align slides, and train the quick area ' +
      'classifier.' + Later + #13#10, '', 1, nil);
    AddRadioButton('DIVA with model training (2.6 GB download)', '', 0, Card, Card, nil);
    if Card then
      AddGroup('Everything above, plus training your own Area segmentation and Cell phenotyping models. Needs 11 GB of free disk ' +
        'space while it installs.', '', 1, nil)
    else
      AddGroup('Needs an NVIDIA graphics card, and this computer has none.', '', 1, nil);
    ItemFontStyle[0] := [fsBold];
    ItemFontStyle[2] := [fsBold];
  end;

  TrainPage := CreateOutputProgressPage('Setting Up Model Training', 'DIVA is installed. This part adds model training.');
  SkipButton := TNewButton.Create(TrainPage);
  SkipButton.Parent := TrainPage.Surface;
  SkipButton.Caption := '&Skip, do it later';
  SkipButton.Width := ScaleX(130);
  SkipButton.Height := WizardForm.NextButton.Height;
  SkipButton.Top := TrainPage.ProgressBar.Top + TrainPage.ProgressBar.Height + ScaleY(20);
  SkipButton.OnClick := @SkipClick;
end;

{ Nothing to choose when it is there already: an update keeps it. }
function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := (PageID = ChoicePage.ID) and HasTraining;
end;

function WantsTraining: Boolean;
begin
  Result := ChoicePage.CheckListBox.Checked[2] and HasCard and not HasTraining and not WizardSilent;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo, MemoGroupInfo,
  MemoTasksInfo: String): String;
begin
  Result := MemoDirInfo + NewLine + NewLine + 'Model training:' + NewLine + Space;
  if HasTraining then
    Result := Result + 'Already installed'
  else if WantsTraining then
    Result := Result + 'Yes (2.6 GB download after DIVA is installed)'
  else
    Result := Result + 'No';
  if MemoTasksInfo <> '' then
    Result := Result + NewLine + NewLine + MemoTasksInfo;
end;

{ Runs the training setup and shows how far it is, until it ends or is skipped. }
procedure SetUpTraining;
var
  Said, Stop, Printed, Ended, First, Text: String;
  Line: AnsiString;
  P, Code, Waited: Integer;
  Over: Boolean;
begin
  Said := ExpandConstant('{tmp}\training-said');
  Stop := ExpandConstant('{tmp}\training-stop');
  Printed := ExpandConstant('{tmp}\training-out');
  Ended := ExpandConstant('{tmp}\training-ended');
  First := '';
  Text := 'Starting…';
  Waited := 0;
  Skipped := False;
  TrainPage.SetText(Text, '');
  TrainPage.ProgressBar.Style := npbstMarquee;
  TrainPage.Show;
  try
    { (through cmd: it leaves a file when the program ends, however it ends) }
    if not Exec(ExpandConstant('{cmd}'), '/c ""' + ExpandConstant('{#TrainExe}') + '" ' + ExpandConstant('{#TrainArgs}') + ' "' + Said +
      '" "' + Stop + '" > "' + Printed + '" 2>&1 & echo. > "' + Ended + '""', ExpandConstant('{app}'), SW_HIDE, ewNoWait, Code) then
    begin
      First := 'failed';
      Text := SysErrorMessage(Code);
    end;
    while (First <> 'done') and (First <> 'failed') do
    begin
      Sleep(100);
      Over := FileExists(Ended);                  { (before what it said last is read) }
      if LoadStringFromFile(Said, Line) then
      begin
        Text := UTF8Decode(Line);
        P := Pos('|', Text);
        First := Copy(Text, 1, P - 1);
        Text := Copy(Text, P + 1, Length(Text));
      end;
      if Over and (First <> 'done') and (First <> 'failed') then
      begin
        First := 'failed';
        Text := 'The setup stopped unexpectedly.';
        if LoadStringFromFile(Printed, Line) then
          Log('Training setup: ' + UTF8Decode(Line));
      end;
      if Skipped then
      begin
        SaveStringToFile(Stop, '', False);
        Waited := Waited + 1;
        TrainPage.SetText('Stopping…', '');
        TrainPage.ProgressBar.Style := npbstMarquee;
        TrainPage.SetProgress(0, 1000);
        if Waited > 300 then                      { (30 s: it goes on by itself then, and does no harm) }
          Exit;
      end
      else if (First <> 'done') and (First <> 'failed') then
      begin
        TrainPage.SetText(Text, '');
        if StrToIntDef(First, -1) >= 0 then
        begin
          TrainPage.ProgressBar.Style := npbstNormal;
          TrainPage.SetProgress(StrToIntDef(First, 0), 1000);
        end
        else
        begin
          TrainPage.ProgressBar.Style := npbstMarquee;
          TrainPage.SetProgress(0, 1000);
        end;
      end;
    end;
  finally
    TrainPage.Hide;
  end;
  if (First = 'failed') and not Skipped then
    MsgBox('DIVA is installed, but model training couldn''t be set up:' + #13#10#13#10 + Text + #13#10#13#10 +
      'Everything else works. To try again, open the Train tab in DIVA.', mbInformation, MB_OK);
end;

{ The older version's folders go aside at once, and are deleted in the background after. }
procedure SetAside(const Name: String);
var
  Old: String;
begin
  Old := ExpandConstant('{app}\.old');
  if DirExists(ExpandConstant('{app}\') + Name) then
  begin
    ForceDirectories(Old);
    RenameFile(ExpandConstant('{app}\') + Name, Old + '\' + Name + GetDateTimeString('yyyymmddhhnnss', #0, #0));
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if CurStep = ssInstall then
  begin
    SetAside('python');
    SetAside('workbench');
    SetAside('licenses');
  end
  else if CurStep = ssPostInstall then
  begin
    if DirExists(ExpandConstant('{app}\.old')) then
      Exec(ExpandConstant('{cmd}'), '/c rd /s /q "' + ExpandConstant('{app}\.old') + '"', '', SW_HIDE, ewNoWait, Code);
    if WantsTraining then
      SetUpTraining;
  end;
end;

{ Updating and uninstalling clear DIVA's own folders, so it never goes into a folder that holds something else. }
function HoldsSomethingElse(const Dir: String): Boolean;
var
  F: TFindRec;
begin
  Result := False;
  if FileExists(Dir + '\workbench\branding.py') or not FindFirst(Dir + '\*', F) then
    Exit;
  try
    repeat
      if (F.Name <> '.') and (F.Name <> '..') then
        Result := True;
    until Result or not FindNext(F);
  finally
    FindClose(F);
  end;
end;

{ Why DIVA can't go into this folder ('' when it can). DIVA's longest file path is about 175 characters; Windows allows 259. }
function Problem(const Dir: String): String;
begin
  Result := '';
  if Length(Dir) > 80 then
    Result := 'The path of this folder is too long for Windows. Choose a shorter one, such as C:\DIVA.'
  else if HoldsSomethingElse(Dir) then
    Result := 'This folder already holds other files. Choose an empty or a new folder for DIVA.';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Free, Total: Int64;
begin
  Result := (CurPageID <> wpSelectDir) or (Problem(WizardDirValue) = '');
  if not Result then
    SuppressibleMsgBox(Problem(WizardDirValue), mbError, MB_OK, IDOK)
  else if (CurPageID = ChoicePage.ID) and WantsTraining and GetSpaceOnDisk64(ExtractFileDrive(WizardDirValue) + '\', Free, Total) and
    (Free < 11000000000) then
  begin
    MsgBox('Model training needs 11 GB of free disk space, and there are ' + IntToStr(Free div 1000000000) + ' GB.' + #13#10#13#10 +
      'Make room, or choose "DIVA only" and add it later.', mbError, MB_OK);
    Result := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := Problem(WizardDirValue);
end;
